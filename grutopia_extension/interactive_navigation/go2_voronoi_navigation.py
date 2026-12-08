"""Reuse exploration Voronoi routes and forward-facing tracking for Go2."""
from collections import OrderedDict
from dataclasses import replace
import hashlib
import math
from functools import lru_cache
from types import SimpleNamespace
from heapq import heappop,heappush
import numpy as np
from scipy.ndimage import binary_dilation,distance_transform_edt,maximum_filter

from grutopia_extension.interactive_navigation.mapping import (
    AStarMapPlanner, OccupancyGridMap, PlanningError, world_segment_clear,
)
from grutopia_extension.interactive_navigation.semantic_voronoi import (
    SemanticVoronoiGraph, VoronoiPathPlanner,
)
from grutopia_extension.interactive_navigation.go2_exploration_tracking import ExplorationPathTracker
from grutopia_extension.interactive_navigation.mapping_runtime import MapNavigationRuntime
from grutopia_extension.interactive_navigation.route_progress import trim_initial_attachment


class ClearanceWeightedVoronoiPlanner(VoronoiPathPlanner):
    """Prefer usable clearance over a marginally shorter skeleton branch."""
    def __init__(self,*args,clearance_weight=.30,**kwargs):
        super().__init__(*args,**kwargs)
        self.clearance_weight=float(clearance_weight)
        if self.clearance_weight<0:raise ValueError('clearance_weight must be nonnegative')
        self.last_weighted_cost=0.

    def _skeleton_path(self,start,goal,skeleton,blocked):
        resolution=self.graph.occupancy.config.grid_resolution
        clearance=distance_transform_edt(~blocked)*resolution
        cost=1.+self.clearance_weight/np.maximum(clearance,resolution)
        frontier=[(0.,start)];scores={start:0.};parents={}
        while frontier:
            _,current=heappop(frontier)
            if current==goal:
                path=[goal]
                while path[-1]!=start:path.append(parents[path[-1]])
                self.last_weighted_cost=scores[goal]*resolution
                return list(reversed(path))
            for dr,dc,step_cost in self._NEIGHBORS:
                neighbor=(current[0]+dr,current[1]+dc)
                if neighbor not in skeleton:continue
                if dr and dc and (blocked[current[0],neighbor[1]] or blocked[neighbor[0],current[1]]):continue
                candidate=scores[current]+step_cost*.5*(cost[current]+cost[neighbor])
                if candidate>=scores.get(neighbor,float('inf')):continue
                scores[neighbor]=candidate;parents[neighbor]=current
                estimate=math.hypot(goal[0]-neighbor[0],goal[1]-neighbor[1])
                heappush(frontier,(candidate+estimate,neighbor))
        raise PlanningError('start and goal connect to different skeleton components')


class ConnectedVoronoiPathPlanner(ClearanceWeightedVoronoiPlanner):
    """Attach both endpoints to a shared reachable exploration skeleton.

    Independent nearest attachments can select two small disconnected spurs
    even when both endpoints can reach the main corridor skeleton.
    """
    def plan(self,start,goal):
        self.shared_component_used=False
        try:return super().plan(start,goal)
        except PlanningError as original:
            if 'different skeleton components' not in str(original):raise
            failure=original
        snapshot=self.graph.cached_snapshot();occupancy=self.graph.occupancy
        blocked=occupancy.inflated_mask() | ~occupancy.observed
        remaining={cell for cell in snapshot.skeleton_cells if not blocked[cell]}
        components=[]
        while remaining:
            seed=remaining.pop();component={seed};queue=[seed]
            while queue:
                row,col=queue.pop()
                for dr,dc,_ in self._NEIGHBORS:
                    neighbor=(row+dr,col+dc)
                    if neighbor not in remaining:continue
                    if dr and dc and (blocked[row,col+dc] or blocked[row+dr,col]):continue
                    remaining.remove(neighbor);component.add(neighbor);queue.append(neighbor)
            components.append(component)
        for component in sorted(components,key=len,reverse=True):
            if len(component)<2:continue
            filtered=replace(snapshot,skeleton_cells=tuple(sorted(component)))
            class ComponentGraph:
                def cached_snapshot(self):return filtered
            graph=ComponentGraph();graph.occupancy=occupancy
            try:
                path=ClearanceWeightedVoronoiPlanner(graph,attach_radius=self.attach_radius,
                    waypoint_spacing=self.waypoint_spacing,observed_only=self.observed_only,
                    clearance_weight=self.clearance_weight).plan(start,goal)
            except PlanningError:continue
            self.shared_component_used=True
            return path
        raise failure


class ExplorationVoronoiRoutes:
    """The exploration skeleton planner over the current known collision layer.

    Contact/parking feasibility remains the SidePushPlanner's responsibility.
    Exploration follows 30 cm skeleton waypoints. Task goals prefer a clear
    straight line and compare checked detours when that line is blocked.
    """
    def __init__(self, planner, cache_size=8):
        self.planner=planner
        self.cache_size=cache_size;self._cache=OrderedDict()
        self.voronoi_plans=0;self.grid_fallbacks=0;self.graph_builds=0
        self.last_plan={}

    def plan(self,start,goal,boxes,*,task_goal=False):
        p=self.planner
        # Reuse the existing body clearance instead of adding another circular
        # inflation on top; that extra inflation disconnects real narrow paths.
        blocked=route_blocked(p,boxes)
        if task_goal and world_segment_clear(start, goal, p.config, blocked):
            self.last_plan = {'engine': 'direct_goal'}
            return ((*goal[:2], 0.),)
        key=hashlib.blake2b(blocked.tobytes(),digest_size=16).digest()
        if key not in self._cache:
            # This mask already includes clearance: do not inflate it twice.
            cfg=replace(p.config,robot_radius=p.resolution/10,
                obstacle_inflation_radius=p.resolution/10,
                static_obstacle_inflation_radius=p.resolution/10)
            occupancy=OccupancyGridMap(cfg);h,w=occupancy.log_odds.shape
            occupancy.static_occupied[:]=blocked[:h,:w]
            occupancy.log_odds[:]=-4;occupancy.observed[:]=True
            graph=SemanticVoronoiGraph(occupancy);graph.update()
            engine=ConnectedVoronoiPathPlanner(graph,waypoint_spacing=.30,observed_only=True,
                clearance_weight=getattr(p,'voronoi_clearance_weight',.30))
            self._cache[key]=(engine,blocked[:h,:w].copy())
            self.graph_builds+=1
            if len(self._cache)>self.cache_size:self._cache.popitem(last=False)
        self._cache.move_to_end(key)
        engine,_=self._cache[key]
        first, last = (*start[:2], 0.), (*goal[:2], 0.)
        occupancy = engine.graph.occupancy
        bend_mask = binary_dilation(blocked) if task_goal else None
        try:
            path=engine.plan(first, last)
        except PlanningError as error:
            self.grid_fallbacks+=1
            self.last_plan={'engine':'grid_astar_fallback','fallback_reason':str(error),
                'same_roadmap_occupancy':True}
            try:
                raw=AStarMapPlanner(occupancy,observed_only=True).plan(first, last)
            except PlanningError:
                return ()
            if task_goal:
                return self._straighten_goal_route(start, raw, bend_mask, blocked)
            cells=[occupancy.world_to_cell(start[:2])]+[occupancy.world_to_cell(point[:2]) for point in raw]
            sampled=engine._sample_along_path(cells,occupancy.inflated_mask(),p.resolution)
            return tuple((*occupancy.cell_to_world(cell),0.) for cell in sampled[1:])
        self.voronoi_plans+=1
        path,skipped=trim_initial_attachment(start,path,
            lambda a,b:AStarMapPlanner.segment_clear(p.cell(a),p.cell(b),blocked))
        self.last_plan={'engine':'exploration_voronoi','waypoint_spacing_m':.30,
            'initial_attachment_waypoints_skipped':skipped,
            'clearance_weight_m':engine.clearance_weight,
            'skeleton_cells':len(engine.graph.cached_snapshot().skeleton_cells),
            'shared_component_attachment':engine.shared_component_used}
        if not task_goal:
            return path
        path = self._straighten_goal_route(start, path, bend_mask, blocked)
        # The skeleton can lead around the long side of an obstacle. Accept
        # a shorter grid alternative if its bends also have room to turn.
        try:
            raw = AStarMapPlanner(occupancy, observed_only=True).plan(first, last)
        except PlanningError:
            return path
        grid_path = self._straighten_goal_route(start, raw, bend_mask, bend_mask if path else blocked)
        if grid_path and p.length(start, grid_path) < p.length(start, path):
            self.last_plan['engine'] = 'clearance_grid_goal'
            return grid_path
        return path

    def _straighten_goal_route(self, start, path, bend_mask, required_mask):
        # Leave one more cell of turning room on new detour chords. At a tight
        # bend keep the original segment if it passes the required clearance.
        anchor = start
        result = []
        index = 0
        while index < len(path):
            for candidate in range(len(path) - 1, index, -1):
                if world_segment_clear(anchor, path[candidate], self.planner.config, bend_mask):
                    index = candidate
                    break
            else:
                if not world_segment_clear(anchor, path[index], self.planner.config, required_mask):
                    return ()
            anchor = path[index]
            result.append(anchor)
            index += 1
        return tuple(result)

    def statistics(self):
        return {'voronoi_plans':self.voronoi_plans,'grid_fallbacks':self.grid_fallbacks,
            'graph_builds':self.graph_builds,'route_radius_m':getattr(self.planner,'navigation_route_radius',self.planner.radius),
            'roadmap_pose_heading':getattr(self.planner,'navigation_pose_heading',None),
            'execution_clearance':'oriented_Go2_body_motion_sweep',
            'map_source':'known_collision_prior_and_simulator_box_poses'}


def decision_recovery_required(planner, boxes, position, heading, tracker=None):
    """Finish a latched recovery maneuver before handing a briefly free pose off.

    The tracker rechecks its motion against every new map and can stop/replan
    if it becomes blocked. A transient free footprint is not a completed
    maneuver; clearing the tracker there repeatedly resets the velocity ramp.
    """
    if tracker is not None and (tracker._buffer_turn_target is not None or tracker._buffer_active):
        return True
    return bool(navigation_body_blocked(planner, boxes, heading)[planner.cell(position)])


def _recovery_reverse_speed(value):
    value=float(value)
    if not math.isfinite(value) or not .35<=value<=.45:
        raise ValueError('Recovery reverse speed must be between .35 and .45 m/s')
    return value


def calibrated_buffer_translation(planner,boxes,position,heading,target,*,reverse_speed=.35):
    """A reachable free pose must also admit an effective, stoppable stride."""
    backend=getattr(planner,'motion_backend',None)
    if backend is not None:return backend.buffer_translation(planner,boxes,position,heading,target,reverse_speed=reverse_speed)
    reverse_speed=_recovery_reverse_speed(reverse_speed)
    delta=np.asarray(target[:2],float)-np.asarray(position[:2],float)
    distance=float(np.linalg.norm(delta))
    if distance<.02 or not body_translation_recovery_clear(planner,boxes,position,heading,target):return None
    c,s=math.cos(heading),math.sin(heading)
    body=np.array([c*delta[0]+s*delta[1],-s*delta[0]+c*delta[1]])/distance
    speed_cap=.40
    if abs(body[1])>abs(body[0]):speed=.35/max(abs(body[1]),1e-9)
    elif body[0]<0:
        speed=reverse_speed/max(abs(body[0]),1e-9)
        # Only a post-stall caller opts into .45. Preserve the small secondary
        # component of its checked ray, and reserve its larger stopping sweep.
        if reverse_speed>.35:speed_cap=max(.40,1.05*reverse_speed)
    else:speed=.25/max(abs(body[0]),1e-9)
    speed=min(speed_cap,speed)
    # Reserve gait response plus slew-limited braking beyond a short target.
    # Do not force the policy into a no-step command just because this ray is
    # too short; the caller will select another observed escape direction.
    travel=max(distance,.60*speed+speed*speed/(2*.65))
    endpoint=np.asarray(position[:2])+delta/distance*travel
    if not body_translation_recovery_clear(planner,boxes,position,heading,endpoint,require_clear_end=False):return None
    return np.array([*(speed*body),0.])


def body_axis_recovery_target(planner,boxes,position,heading,*,excluded=(),maximum_distance=.4,away_direction=None,
                              reverse_speed=.35,target_ok=None):
    """Prefer body axes or a near-body-axis reverse push direction after stalling.

    Every candidate retains the original full-body recovery sweep, calibrated
    stride/braking space, all boxes/unknown cells and observed release reserve.
    The caller may request the validated post-stall reverse speed; its
    larger stride and braking space is checked before accepting a primitive.
    """
    from grutopia_extension.interactive_navigation.go2_contact_control import observed_release_braking_clear
    forward=np.array([math.cos(heading),math.sin(heading)]);left=np.array([-forward[1],forward[0]])
    candidates=[('backward',-forward)]
    if away_direction is not None:
        away=np.asarray(away_direction,float).reshape(2);length=np.linalg.norm(away)
        if np.isfinite(away).all() and length>1e-9:
            away=away/length
            if np.dot(away,-forward)>.75:candidates.append(('push_axis',away))
    candidates.extend([('left',left),('right',-left)])
    for name,direction in candidates:
        if name in excluded:continue
        for distance in [.20,.30,.15,.40]:
            if distance>maximum_distance+1e-9:continue
            target=np.asarray(position[:2],float)+distance*direction
            if not observed_release_braking_clear(planner,boxes,target,heading):continue
            command=calibrated_buffer_translation(planner,boxes,position,heading,target,reverse_speed=reverse_speed)
            if command is None:continue
            # The reverse push axis can differ slightly from the body axis;
            # keep its secondary command small rather than reselecting the
            # strongly coupled request that failed to initiate the gait.
            if name=='push_axis' and (command[0]>=0 or abs(command[1])>.25*abs(command[0])):continue
            if target_ok is not None and not target_ok(target):continue
            return {'axis':name,'target':target,'command':command,'distance_m':distance,'reverse_speed_mps':float(reverse_speed)}
    return None


class ForwardExplorationPathTracker(ExplorationPathTracker):
    """Use the exploration carrot/yaw law, facing the path before walking."""
    def __init__(self,start,path,lookahead=.55,guard_motion=True,buffer_reverse_speed=.35):
        super().__init__(start,path,lookahead=lookahead,fixed_heading=None)
        self.guard_motion=guard_motion
        self.buffer_reverse_speed=_recovery_reverse_speed(buffer_reverse_speed)
        self._buffer_replan=False
        self._buffer_active=False;self._buffer_target=None
        self._turn_ramp_ticks=0;self._turn_ramp_sign=0.
        self._heading_recovery=False
        self._local_turn_ticks=0;self._local_turn_sign=0.
        self._corner_maneuver=None
        self._buffer_turn_target=None
        self._buffer_turn_blocked_since=None

    def _checked_buffer_command(self,planner,boxes,position,heading,target):
        return calibrated_buffer_translation(planner,boxes,position,heading,target,
            reverse_speed=getattr(self,'buffer_reverse_speed',.35))

    def set_checked_buffer_target(self,position,heading,planner,boxes,target):
        if self._checked_buffer_command(planner,boxes,position,heading,target) is None:return False
        self._buffer_target=np.asarray(target[:2],float).copy();self._buffer_active=True
        self._buffer_turn_target=None;self._buffer_turn_blocked_since=None
        self._heading_recovery=False;self._buffer_replan=False;self._corner_maneuver=None
        self._turn_ramp_ticks=0;self._turn_ramp_sign=0.
        return True

    def action(self,position,heading,planner,boxes):
        planner.robot_heading=heading
        if self._buffer_turn_target is not None:
            # Once recovery starts a turn, a newly feasible translation is
            # not a reason to cancel it. Cell rounding used to alternate yaw
            # and backing about ten times per second, before the gait moved.
            now=float(getattr(planner,'control_time',0.))
            error=(self._buffer_turn_target-heading+math.pi)%(2*math.pi)-math.pi
            state={'target':list(map(float,position[:2])), 'recovering_buffer':True,
                   'needs_replan':False,'controller':'latched_body_recovery_turn',
                   'target_heading_rad':self._buffer_turn_target}
            if abs(error)<.05:
                self._buffer_turn_target=None;self._turn_ramp_ticks=0
                return {'move_by_speed':[0.,0.,0.]},{**state,'needs_replan':True}
            if not turn_reduces_overlap(planner,boxes,position,heading,heading+error):
                if self._buffer_turn_blocked_since is None:self._buffer_turn_blocked_since=now
                retry=now-self._buffer_turn_blocked_since>1.
                if retry:self._buffer_turn_target=None
                return {'move_by_speed':[0.,0.,0.]},{**state,'needs_replan':retry,
                    'controller':'recovery_turn_observation_hold'}
            self._buffer_turn_blocked_since=None
            rotation=math.copysign(min(.8,.4+.01*self._turn_ramp_ticks),error)
            self._turn_ramp_ticks+=1
            return {'move_by_speed':[0.,0.,rotation]},state
        if self._corner_maneuver is not None:
            result=self._corner_maneuver.action(position,heading,planner,boxes)
            if result is not None:
                if self._corner_maneuver.failed:self._corner_maneuver=None
                return result
            self._corner_maneuver=None
        actual_body=navigation_body_blocked(planner,boxes,heading)
        if getattr(planner,'layered_local_control',False):
            # Global circular clearance guides route selection. Its halo is
            # not a second rigid robot: local motion uses the actual oriented
            # footprint, followed by the coupled translation/rotation sweep.
            self._route_blocked=actual_body
        else:self._route_blocked=route_blocked(planner,boxes)
        combined=self._route_blocked | actual_body
        cell=planner.cell(position)
        nominal=getattr(planner,'navigation_pose_heading',None)
        if nominal is not None and planner.valid_cell(cell):
            error=(nominal-heading+math.pi)%(2*math.pi)-math.pi
            nominal_free=not navigation_body_blocked(planner,boxes,nominal)[cell]
            current_blocked=navigation_body_blocked(planner,boxes,heading)[cell]
            if self._heading_recovery and not current_blocked:
                # Once the current footprint is free, let the path controller
                # choose the next heading. Continuing to force the original
                # nominal yaw can turn away from a safe corridor approach.
                self._heading_recovery=False;self._buffer_replan=False
                self._turn_ramp_ticks=0
            if (self._heading_recovery or current_blocked) and nominal_free and abs(error)>.03:
                if turn_reduces_overlap(planner,boxes,position,heading,heading+error):
                    self._heading_recovery=True;self._buffer_active=False;self._buffer_target=None;self._buffer_replan=False
                    rotation=math.copysign(min(1.,.40+.01*self._turn_ramp_ticks),error)
                    self._turn_ramp_ticks+=1
                    return {'move_by_speed':[0.,0.,rotation]},{'target':list(map(float,position[:2])),'recovering_buffer':True,
                        'needs_replan':False,'controller':'footprint_heading_recovery','heading_error_rad':float(error)}
        if planner.valid_cell(cell) and (combined[cell] or self._buffer_active):
            clearance=distance_transform_edt(~combined)*planner.resolution
            # The selected target includes the checked escape direction and
            # room for an effective stride. A first free intermediate cell
            # can be only millimeters past the obstacle boundary; stopping
            # there repeatedly cancels the gait before reaching that target.
            local_control=getattr(planner,'layered_local_control',False)
            target_reached=(self._buffer_target is not None and cell==planner.cell(self._buffer_target))
            if self._buffer_active and not combined[cell] and (target_reached if local_control else clearance[cell]>.08):
                released_target=self._buffer_target.tolist()
                self._buffer_active=False;self._buffer_target=None
                self._buffer_replan=not getattr(planner,'layered_local_control',False)
                return {'move_by_speed':[0.,0.,0.]},{'target':released_target,
                    'recovering_buffer':False,'needs_replan':True,'buffer_cleared_replan':True,
                    'controller':'calibrated_navigation_buffer_exit'}
            raw=planner.free.copy()
            for box in boxes:raw &= ~planner.box_mask(box)
            # The actual footprint already defines clearance. A further
            # 12 cm free-pose halo excluded short, valid contact withdrawals.
            safe=(~combined if getattr(planner,'layered_local_control',False)
                  else distance_transform_edt(~combined)*planner.resolution>.12)
            if not safe.any():safe=~combined
            _,nearest=distance_transform_edt(~safe,return_indices=True)
            row,col=nearest[:,cell[0],cell[1]]
            candidate=np.array([planner.limits[0][0]+(col+.5)*planner.resolution,
                planner.limits[1][0]+(row+.5)*planner.resolution])
            if self._buffer_target is None or combined[planner.cell(self._buffer_target)]:self._buffer_target=candidate
            if getattr(planner,'layered_local_control',False) and self._checked_buffer_command(planner,boxes,position,heading,self._buffer_target) is None:
                # The old recovery checked only the centre ray and could drag
                # a paw through furniture on its way to a free destination.
                r,c=cell;span=int(1./planner.resolution)
                candidates=[candidate]
                for offset in [0.,math.pi/2,math.pi,3*math.pi/2]:
                    unit=np.array([math.cos(heading+offset),math.sin(heading+offset)])
                    candidates.extend(np.asarray(position[:2])+length*unit for length in [.10,.15,.20,.30,.40])
                for rr in range(max(0,r-span),min(safe.shape[0],r+span+1),2):
                    for cc in range(max(0,c-span),min(safe.shape[1],c+span+1),2):
                        if safe[rr,cc]:candidates.append(np.array([planner.limits[0][0]+(cc+.5)*planner.resolution,
                            planner.limits[1][0]+(rr+.5)*planner.resolution]))
                candidates.sort(key=lambda point:np.linalg.norm(point-np.asarray(position[:2])))
                target=next((point for point in candidates[:100] if self._checked_buffer_command(
                    planner,boxes,position,heading,point) is not None),None)
                if target is None:
                    goal=np.asarray(self._planned_path[-1][:2])
                    desired=math.atan2(goal[1]-position[1],goal[0]-position[0])
                    trials=[desired,heading-math.pi/8,heading+math.pi/8,heading-math.pi/4,heading+math.pi/4]
                    trials.sort(key=lambda theta:abs((theta-heading+math.pi)%(2*math.pi)-math.pi))
                    for theta in trials:
                        delta=(theta-heading+math.pi)%(2*math.pi)-math.pi
                        if abs(delta)<.03:continue
                        if turn_reduces_overlap(planner,boxes,position,heading,heading+delta):
                            sign=math.copysign(1.,delta)
                            if sign!=self._turn_ramp_sign:self._turn_ramp_ticks=0
                            self._turn_ramp_sign=sign
                            rotation=sign*min(.8,.4+.01*self._turn_ramp_ticks);self._turn_ramp_ticks+=1
                            self._buffer_turn_target=heading+delta
                            self._buffer_turn_blocked_since=None
                            self._buffer_target=None;self._buffer_active=False
                            return {'move_by_speed':[0.,0.,rotation]},{'target':list(map(float,position[:2])),
                                'recovering_buffer':True,'needs_replan':False,'controller':'body_safe_recovery_turn',
                                'target_heading_rad':self._buffer_turn_target}
                    return {'move_by_speed':[0.,0.,0.]},{'target':list(map(float,position[:2])),
                        'recovering_buffer':True,'needs_replan':True,'controller':'no_body_safe_buffer_exit'}
                self._buffer_target=target
            target=self._buffer_target;self._buffer_active=True
            state={'target':target.tolist(),'recovering_buffer':True,'needs_replan':False,
                'controller':'calibrated_navigation_buffer_exit'}
            if not raw[cell] or not AStarMapPlanner.segment_clear(cell,planner.cell(target),~raw):
                state['needs_replan']=True
                return {'move_by_speed':[0.,0.,0.]},state
            delta=target-np.asarray(position[:2]);world=.25*delta/max(np.linalg.norm(delta),1e-9)
            c,s=math.cos(heading),math.sin(heading)
            command=[float(c*world[0]+s*world[1]),float(-s*world[0]+c*world[1]),0.]
            if getattr(planner,'layered_local_control',False):
                calibrated=self._checked_buffer_command(planner,boxes,position,heading,target)
                if calibrated is None:
                    self._buffer_active=False;self._buffer_target=None
                    return {'move_by_speed':[0.,0.,0.]},{**state,'needs_replan':True}
                command=calibrated.tolist();state['calibrated_buffer_motion']=True
                state['buffer_reverse_speed_mps']=getattr(self,'buffer_reverse_speed',.35)
            return {'move_by_speed':command},state
        action,state=super().action(position,heading,planner,boxes)
        state['controller']='exploration_carrot_and_path_heading'
        if self._buffer_replan:
            state['needs_replan']=True;state['buffer_cleared_replan']=True
            return {'move_by_speed':[0.,0.,0.]},state
        if state['recovering_buffer']:
            raw=planner.free.copy()
            for box in boxes:raw &= ~planner.box_mask(box)
            if not AStarMapPlanner.segment_clear(planner.cell(position),planner.cell(state['target']),~raw):
                state['needs_replan']=True
                return {'move_by_speed':[0.,0.,0.]},state
            command=action['move_by_speed'];norm=np.linalg.norm(command[:2])
            if norm>1e-9:command[:2]=[float(v*.25/norm) for v in command[:2]]
            command[2]=0.;state['controller']='calibrated_clearance_buffer_exit'
            return action,state
        if state['needs_replan']:
            if getattr(planner,'layered_local_control',False):
                maneuver=self._begin_corner_maneuver(position,heading,planner,boxes)
                if maneuver is not None:return maneuver
                delta=np.asarray(state['target'])-np.asarray(position[:2])
                desired=math.atan2(delta[1],delta[0])
                error=(desired-heading+math.pi)%(2*math.pi)-math.pi
                rotation=self._local_turn_request(math.copysign(1.,error))
                if abs(error)>.08 and body_motion_clear(planner,boxes,position,heading,0.,rotation):
                    state={**state,'needs_replan':False,'controller':'align_to_global_guidance','foot_clearance_turn':True}
                    return self._calibrate_local_action({'move_by_speed':[0.,0.,rotation]},state,position,heading,planner,boxes)
            return action,state
        if not self.guard_motion:
            state['controller']='pure_exploration_velocity_action_for'
            vf,vl,rotation=action['move_by_speed']
            if not body_motion_clear(planner,boxes,position,heading,vf,rotation,lateral=vl):
                if getattr(planner,'layered_local_control',False):
                    maneuver=self._begin_corner_maneuver(position,heading,planner,boxes)
                    if maneuver is not None:return maneuver
                turn_request=self._local_turn_request(rotation) if abs(rotation)>1e-8 else 0.
                if (getattr(planner,'layered_local_control',False) and abs(rotation)>.2 and
                        body_motion_clear(planner,boxes,position,heading,0.,turn_request)):
                    action={'move_by_speed':[0.,0.,turn_request]};state['foot_clearance_turn']=True
                    state['turn_before_translation']=True
                elif np.linalg.norm([vf,vl])>1e-8 and body_motion_clear(planner,boxes,position,heading,vf,0.,lateral=vl):
                    action={'move_by_speed':[vf,vl,0.]};state['foot_clearance_translation']=True
                else:
                    delta=np.asarray(state['target'])-np.asarray(position[:2]);c,s=math.cos(heading),math.sin(heading)
                    body_delta=np.array([c*delta[0]+s*delta[1],-s*delta[0]+c*delta[1]])
                    candidates=[]
                    for axis in [0,1]:
                        if abs(body_delta[axis])<1e-5:continue
                        command=np.zeros(2);command[axis]=math.copysign(.25,body_delta[axis])
                        if body_motion_clear(planner,boxes,position,heading,float(command[0]),0.,lateral=float(command[1])):
                            candidates.append((abs(body_delta[axis]),command))
                    if candidates:
                        _,command=max(candidates,key=lambda entry:entry[0])
                        action={'move_by_speed':[float(command[0]),float(command[1]),0.]}
                        state['foot_clearance_axis_step']=True
                        return self._calibrate_local_action(action,state,position,heading,planner,boxes)
                    if abs(rotation)>1e-8 and body_motion_clear(planner,boxes,position,heading,0.,rotation):
                        action={'move_by_speed':[0.,0.,rotation]};state['foot_clearance_turn']=True
                    else:
                        state['needs_replan']=True;state['foot_motion_blocked']=True
                        action={'move_by_speed':[0.,0.,0.]}
            return self._calibrate_local_action(action,state,position,heading,planner,boxes)
        delta=np.asarray(state['target'])-np.asarray(position[:2])
        distance=float(np.linalg.norm(delta))
        if distance<1e-6:return action,state
        desired=math.atan2(delta[1],delta[0])
        error=(desired-heading+math.pi)%(2*math.pi)-math.pi
        state['heading_error_rad']=float(error)
        rotation=float(action['move_by_speed'][2])
        # Keep the original exploration world direction, including its small
        # turn corrections. Scale both body components together so the
        # checked carrot chord is preserved while yaw catches up smoothly.
        factor=max(0.,math.cos(error))**2 if abs(error)<math.pi/2 else 0.
        forward=float(action['move_by_speed'][0])*factor
        lateral=float(action['move_by_speed'][1])*factor
        coupled=body_motion_clear(planner,boxes,position,heading,forward,rotation,lateral=lateral)
        translation=body_motion_clear(planner,boxes,position,heading,forward,0.,lateral=lateral)
        if not coupled or not translation:
            turn=math.copysign(max(abs(rotation),1.0),rotation) if abs(rotation)>1e-8 else 0.
            if abs(turn)>1e-8 and body_motion_clear(planner,boxes,position,heading,0.,turn):
                forward=0.;lateral=0.;rotation=turn;state['motion_adjustment']='turn_before_advancing'
            elif np.linalg.norm([forward,lateral])>1e-8 and translation:
                rotation=0.;state['motion_adjustment']='advance_to_turn_clearance'
            else:
                state['needs_replan']=True;state['blocked_motion_sweep']=True
                return {'move_by_speed':[0.,0.,0.]},state
        if np.linalg.norm([forward,lateral])<1e-8 and abs(rotation)>1e-8:
            sign=math.copysign(1.,rotation)
            if sign!=self._turn_ramp_sign:self._turn_ramp_ticks=0
            self._turn_ramp_sign=sign
            limit=.40+.01*self._turn_ramp_ticks
            rotation=sign*min(abs(rotation),limit)
            self._turn_ramp_ticks+=1
            state['ramped_in_place_turn']=True
        else:self._turn_ramp_ticks=0;self._turn_ramp_sign=0.
        return {'move_by_speed':[forward,lateral,rotation]},state

    def _local_turn_request(self,rotation):
        sign=math.copysign(1.,rotation)
        ticks=self._local_turn_ticks if sign==self._local_turn_sign else 0
        return sign*min(1.,.4+.01*ticks)

    def _begin_corner_maneuver(self,position,heading,planner,boxes):
        backend=getattr(planner,'motion_backend',None)
        if backend is not None:return backend.corner_maneuver(position,heading,planner,boxes)
        target=super()._lookahead_target(np.asarray(position[:2],float))
        delta=np.asarray(target)-np.asarray(position[:2])
        if np.linalg.norm(delta)<.05:return None
        desired=math.atan2(delta[1],delta[0])
        if abs((desired-heading+math.pi)%(2*math.pi)-math.pi)<.12:return None
        from grutopia_extension.interactive_navigation.local_turn_maneuver import LocalTurnManeuver
        self._corner_maneuver=LocalTurnManeuver(desired)
        self._buffer_active=False;self._buffer_target=None;self._buffer_replan=False
        result=self._corner_maneuver.action(position,heading,planner,boxes)
        if result is None or self._corner_maneuver.failed:
            self._corner_maneuver=None
            return None
        return result

    def _calibrate_local_action(self,action,state,position,heading,planner,boxes):
        backend=getattr(planner,'motion_backend',None)
        if backend is not None:return backend.local_action(action,state,position,heading,planner,boxes)
        if not getattr(planner,'layered_local_control',False):return action,state
        vx,vy,rotation=action['move_by_speed']
        if (state.get('foot_clearance_translation') or state.get('foot_clearance_axis_step')) and abs(vx)<.05 and .03<abs(vy)<.30:
            request=math.copysign(.30,vy)
            if body_motion_clear(planner,boxes,position,heading,0.,0.,lateral=request):
                action={'move_by_speed':[0.,request,0.]}
                state['calibrated_local_sidestep']=True
        vx,vy,rotation=action['move_by_speed']
        if abs(vx)+abs(vy)<1e-8 and abs(rotation)>1e-8:
            sign=math.copysign(1.,rotation)
            if sign!=self._local_turn_sign:self._local_turn_ticks=0
            self._local_turn_sign=sign
            request=self._local_turn_request(rotation)
            if body_motion_clear(planner,boxes,position,heading,0.,request):
                action={'move_by_speed':[0.,0.,request]};state['calibrated_local_turn']=True
            self._local_turn_ticks+=1
        else:self._local_turn_ticks=0;self._local_turn_sign=0.
        return action,state

    def _tracking_segment_clear(self,start,target):
        return AStarMapPlanner.segment_clear(self._planner.cell(start),self._planner.cell(target),self._route_blocked)

    def _lookahead_target(self,position):
        if not self.guard_motion:
            original=self.velocity_lookahead_distance
            try:
                for distance in [original,.35,.20,.10,.05,.025]:
                    if distance>original:continue
                    self.velocity_lookahead_distance=distance
                    target=MapNavigationRuntime._lookahead_target(self,np.asarray(position[:2]))
                    if self._tracking_segment_clear(position,target):return target
                return target
            finally:self.velocity_lookahead_distance=original
        return super()._lookahead_target(position)


def route_blocked(planner,boxes):
    """Use the existing heading-independent navigation clearance for the graph."""
    pose=getattr(planner,'navigation_pose_heading',None)
    if pose is not None:return navigation_body_blocked(planner,boxes,pose)
    if getattr(planner,'planning_scope','local')=='global' and getattr(planner,'planning_observed',None) is not None:
        return planner.blocked(boxes)
    radius=getattr(planner,'navigation_route_radius',planner.radius)
    if radius!=planner.radius:
        raw=planner.free.copy()
        for box in boxes:
            mask=planner.box_mask(box)
            if mask is None:raise ValueError('Box outside navigation grid')
            raw &= ~mask
        return distance_transform_edt(raw)*planner.resolution<=radius
    if not hasattr(planner,'robot_heading'):return planner.blocked(boxes)
    saved=planner.robot_heading
    try:
        planner.robot_heading=None
        return planner.blocked(boxes)
    finally:planner.robot_heading=saved


def navigation_footprint_samples(planner,margin=0.):
    geometry=getattr(planner,'body_geometry',None)
    if geometry is not None:return geometry.samples(planner.resolution,margin)
    halfwidth=getattr(planner,'navigation_half_width',.22)+margin
    # Include both extrema; arange omitted the last 2 cm of the front and
    # produced an asymmetric width when dimensions were not grid multiples.
    return np.meshgrid(np.linspace(-.32-margin,.50+margin,int(math.ceil((.82+2*margin)/planner.resolution))+1),
        np.linspace(-halfwidth,halfwidth,int(math.ceil(2*halfwidth/planner.resolution))+1))


def _recovery_translation_samples(position,delta,limits,resolution):
    """Cover every crossed base cell, retaining every original sample.

    A diagonal can cross two grid edges between uniform samples, so a safe
    endpoint/long stride does not imply a safe short executed prefix. Cell
    interval midpoints expose those intermediate poses. The interval's end
    also bounds how far unchanged overlap persists before the next cell.
    """
    distance=float(np.linalg.norm(delta))
    count=max(2,int(np.ceil(distance/resolution))+1)
    samples={float(f):float(f) for f in np.linspace(0.,1.,count)}
    cuts=[0.,1.]
    for axis in [0,1]:
        if abs(delta[axis])<1e-12:continue
        first=(position[axis]-limits[axis][0])/resolution
        last=(position[axis]+delta[axis]-limits[axis][0])/resolution
        for edge in range(math.floor(min(first,last))+1,math.ceil(max(first,last))):
            fraction=(limits[axis][0]+edge*resolution-position[axis])/delta[axis]
            if 0.<fraction<1.:cuts.append(float(fraction))
    cuts=sorted(set(cuts))
    for fraction in cuts:samples[fraction]=max(samples.get(fraction,0.),fraction)
    for first,last in zip(cuts,cuts[1:]):
        middle=(first+last)/2
        samples[middle]=max(samples.get(middle,0.),last)
    return sorted(samples.items())


class BodySweepMap:
    """Reuse one occupancy snapshot and its lazy distance field for a control decision."""

    def __init__(self, planner, boxes):
        self.raw = planner.free.copy()
        self.penetration = None
        for box in boxes:
            mask = planner.box_mask(box)
            if mask is None:
                self.raw = None
                break
            self.raw &= ~mask

    def distance(self, resolution):
        if self.penetration is None:
            self.penetration = distance_transform_edt(~self.raw) * resolution
        return self.penetration


def body_translation_recovery_clear(planner, boxes, position, heading, target, require_clear_end=True, *, sweep=None):
    """Allow existing mild overlap to decrease, never a deeper/new body collision."""
    sweep = BodySweepMap(planner, boxes) if sweep is None else sweep
    raw = sweep.raw
    if raw is None or (getattr(planner, 'clip_sweep_boxes', False) and not raw.any()):
        return False
    xx,yy=navigation_footprint_samples(planner);c,s=math.cos(heading),math.sin(heading)
    dx=np.rint((c*xx-s*yy)/planner.resolution).astype(int)
    dy=np.rint((s*xx+c*yy)/planner.resolution).astype(int)
    position=np.asarray(position[:2],float);target=np.asarray(target[:2],float);delta=target-position
    if (not np.isfinite(position).all() or not np.isfinite(target).all()
            or not planner.valid_cell(planner.cell(position)) or not planner.valid_cell(planner.cell(target))):return False
    distance=float(np.linalg.norm(delta))
    first=None;last=None;initial_hit=None;initial_depth=None
    penetration=None
    for fraction,cell_interval_end in _recovery_translation_samples(position,delta,planner.limits,planner.resolution):
        r,col=planner.cell(position+fraction*delta);rows=r+dy;cols=col+dx
        if rows.min()<0 or cols.min()<0 or rows.max()>=raw.shape[0] or cols.max()>=raw.shape[1]:return False
        hit=~raw[rows,cols]
        overlap=int(hit.sum())
        if first == 0 or (first is None and overlap == 0):
            # From a clear start every sampled footprint must remain clear.
            if overlap:return False
            first=last=0
            continue
        if penetration is None:
            penetration=sweep.distance(planner.resolution)
        depth=penetration[rows,cols]
        if first is None:
            first=overlap
            # Cell-center and rotated-footprint rounding can move a corner
            # contact by one sample while sliding away. Localize that grid
            # uncertainty to the original contact neighborhood; total overlap
            # and penetration still may not increase.
            initial_hit=maximum_filter(hit.astype(np.uint8),size=3,mode='constant').astype(bool)
            initial_depth=maximum_filter(depth,size=3,mode='constant')
        # Track contact by body sample, not by world cell: sliding out of an
        # existing wall overlap visits different wall cells but is valid.
        # No distant clear body sample may acquire a new contact, and existing
        # contacts may not deepen. Endpoint clearance remains mandatory.
        if (hit & ~initial_hit).any():return False
        if (depth>initial_depth+1e-9).any():return False
        if last is not None and overlap>last:return False
        if first>0 and cell_interval_end*distance>max(.05,2*planner.resolution) and overlap>=first:return False
        last=overlap
    return last==0 if require_clear_end else last<=first


def navigation_body_blocked(planner,boxes,heading):
    """Protect the full standing/gait footprint, including front paws."""
    import cv2
    raw=planner.free.copy()
    for box in boxes:raw &= ~planner.box_mask(box)
    xx,yy=navigation_footprint_samples(planner);c,s=math.cos(heading),math.sin(heading)
    dx=np.rint((c*xx-s*yy)/planner.resolution).astype(int).ravel()
    dy=np.rint((s*xx+c*yy)/planner.resolution).astype(int).ravel()
    x0,x1=dx.min(),dx.max();y0,y1=dy.min(),dy.max()
    kernel=np.zeros((y1-y0+1,x1-x0+1),np.uint8);kernel[dy-y0,dx-x0]=1
    valid=cv2.erode(raw.astype(np.uint8),kernel,anchor=(-x0,-y0),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    return ~valid.astype(bool)


def turn_reduces_overlap(planner,boxes,position,first,last):
    """Permit recovery only when modeled foot overlap does not worsen."""
    raw=planner.free.copy()
    for box in boxes:raw &= ~planner.box_mask(box)
    row,col=planner.cell(position)
    xx,yy=navigation_footprint_samples(planner);counts=[]
    for angle in np.linspace(first,last,19):
        c,s=math.cos(angle),math.sin(angle)
        cols=col+np.rint((c*xx-s*yy)/planner.resolution).astype(int)
        rows=row+np.rint((s*xx+c*yy)/planner.resolution).astype(int)
        if rows.min()<0 or cols.min()<0 or rows.max()>=raw.shape[0] or cols.max()>=raw.shape[1]:return False
        counts.append(int((~raw[rows,cols]).sum()))
    return counts[-1]==0 and max(counts)<=counts[0]


@lru_cache(maxsize=128)
def _fixed_collision_samples(sampler,resolution,half_width,geometry,margin):
    """Cache only immutable body dimensions, never map or collision results."""
    shape=SimpleNamespace(resolution=resolution,navigation_half_width=half_width,body_geometry=geometry)
    xx,yy=sampler(shape,margin)
    xx.setflags(write=False);yy.setflags(write=False)
    return xx,yy


def _collision_samples(planner,margin):
    from grutopia_extension.interactive_navigation.body_geometry import BodyFootprint
    geometry=getattr(planner,'body_geometry',None)
    if geometry is not None and type(geometry) is not BodyFootprint:
        return navigation_footprint_samples(planner,margin)
    return _fixed_collision_samples(navigation_footprint_samples,planner.resolution,
                                    getattr(planner,'navigation_half_width',.22),geometry,margin)


def _body_samples_clear(planner,raw,positions,angles,xx,yy):
    """Evaluate the existing pose/foot samples together, without subsampling."""
    cells=np.asarray([planner.cell(position) for position in positions],dtype=int)
    c=np.asarray([math.cos(angle) for angle in angles])[:,None]
    s=np.asarray([math.sin(angle) for angle in angles])[:,None]
    xx=np.asarray(xx).reshape(1,-1);yy=np.asarray(yy).reshape(1,-1)
    cols=cells[:,1,None]+np.rint((c*xx-s*yy)/planner.resolution).astype(int)
    rows=cells[:,0,None]+np.rint((s*xx+c*yy)/planner.resolution).astype(int)
    if rows.min()<0 or cols.min()<0 or rows.max()>=raw.shape[0] or cols.max()>=raw.shape[1]:return False
    return bool(raw[rows,cols].all())


def body_motion_clear(planner,boxes,position,heading,forward,rotation,horizon=.25,lateral=0.,*,margin=0.,sweep=None):
    """Check the body over the next coupled forward/yaw movement, not a full
    future turn about a stationary center. Pose spacing is below one map cell.
    """
    raw = (BodySweepMap(planner, boxes) if sweep is None else sweep).raw
    if raw is None:
        return False
    xx,yy=_collision_samples(planner,margin)
    origin=np.asarray(position[:2])
    # Retain the cheap rejection of an already occupied starting footprint.
    if not _body_samples_clear(planner,raw,[origin],[heading],xx,yy):return False
    if horizon==0. or (forward==0. and lateral==0. and rotation==0.):return True
    times=np.linspace(0.,horizon,19)[1:]
    angles=heading+rotation*times
    if abs(rotation)>1e-8:
        sine=np.asarray([math.sin(angle) for angle in angles])
        cosine=np.asarray([math.cos(angle) for angle in angles])
        delta=forward/rotation*np.column_stack((sine-math.sin(heading),math.cos(heading)-cosine))
        delta+=lateral/rotation*np.column_stack((cosine-math.cos(heading),sine-math.sin(heading)))
    else:
        delta=times[:,None]*np.array([forward*math.cos(heading)-lateral*math.sin(heading),
                                     forward*math.sin(heading)+lateral*math.cos(heading)])
    return _body_samples_clear(planner,raw,origin+delta,angles,xx,yy)


def body_rotation_clear(planner,boxes,position,first_heading,last_heading,margin=0.):
    """Check the same oriented Go2 footprint locally through a heading sweep."""
    raw=planner.free.copy()
    for box in boxes:
        mask=planner.box_mask(box)
        if mask is None:return False
        raw &= ~mask
    xx,yy=_collision_samples(planner,margin)
    if not _body_samples_clear(planner,raw,[position],[first_heading],xx,yy):return False
    if first_heading==last_heading:return True
    angles=np.linspace(first_heading,last_heading,19)[1:]
    return _body_samples_clear(planner,raw,[position]*len(angles),angles,xx,yy)


def update_task_cameras(first_camera,third_camera,position,orientation):
    """Same actual-yaw update as the pure exploration recording session."""
    if first_camera is not None:first_camera.update_pose(position,orientation)
    if third_camera is not None:third_camera.update_pose(position,orientation)
