"""Goal-directed frontiers and box decisions using only observed map cells."""
import math
import copy
import numpy as np
from scipy.ndimage import binary_dilation, binary_propagation, label
from scipy.spatial import cKDTree
from grutopia_extension.interactive_navigation.box_push_navigation import BoxDecision
from grutopia_extension.interactive_navigation.mapping import AStarMapPlanner
from grutopia_extension.interactive_navigation.semantic_voronoi import SemanticVoronoiGraph
from grutopia_extension.interactive_navigation.exploration_frontiers import local_unknown


def _frontier_viewpoints(grid, reachable, available_poses, view_radius):
    """Yield reachable observation poses and the unknown boundary cells visible from them."""
    occupied = grid.occupied_mask()
    # Sightlines can cross an obstacle's clearance buffer. Robot waypoints
    # come from the reachable component of the inflated navigation map.
    connected_free = binary_propagation(reachable, mask=grid.observed & ~occupied)
    boundary = np.argwhere(~grid.observed & ~occupied & binary_dilation(connected_free))
    if not len(boundary):
        return
    poses = np.asarray(list(available_poses))
    if not len(poses):
        return
    tree = cKDTree(poses)
    radius_cells = view_radius / grid.config.grid_resolution
    sight_blocked = ~grid.observed | occupied
    for row, col in boundary:
        edge = (row, col)
        sight_blocked[edge] = False  # Only the last cell of the sightline can be unknown.
        nearby = poses[tree.query_ball_point(edge, radius_cells)]
        distances = np.sum((nearby - edge) ** 2, axis=1)
        for index in np.argsort(distances, kind='stable'):
            pose = tuple(nearby[index])
            if AStarMapPlanner.segment_clear(pose, edge, sight_blocked):
                yield pose, edge
                break
        sight_blocked[edge] = True


class OnlineGoalSelector:
    def __init__(self):
        self.visited={};self.last_frontier=None;self.selection_count=0
        self.deferred={}

    @staticmethod
    def initial_turn_cost(layers,start,path):
        """Charge a modest travel-equivalent cost for turning toward a frontier.

        Only rank already observed, collision-checked routes. This does not
        change the task goal, map, execution mask, or motion safety checks.
        """
        heading=getattr(layers,'robot_yaw',None)
        if heading is None:return 0.
        for point in path:
            delta=np.asarray(point[:2])-np.asarray(start[:2])
            if np.linalg.norm(delta)<.10:continue
            error=(math.atan2(delta[1],delta[0])-heading+math.pi)%(2*math.pi)-math.pi
            return .30*abs(error)
        return 0.

    def defer_frontier(self,xy,now):
        # Cooldown applies to a local region, so a neighboring grid cell cannot
        # immediately restart the same unproductive maneuver. It never rejects
        # the actual task goal, and expires within the ordinary observation wait.
        self.deferred[self.key(xy)]=(np.asarray(xy[:2],float).copy(),float(now)+6.)

    def refresh_reference(self,layers,start,endpoint,now):
        """Recompute the display reference without reselecting a control goal."""
        p=layers.planner
        with layers.global_planning() as boxes:
            current=p.path(start,endpoint,boxes)
            length=p.length(start,current) if current else float('inf')
        if layers.decision is not None and layers.decision.get('kind') in ['explore','navigate']:
            fields={'reference_start':list(map(float,start[:2])),'reference_path':current,
                'reference_length_m':length if np.isfinite(length) else None,'reference_updated_time_s':float(now),
                'reference_target':list(map(float,endpoint[:2])),'reference_role':'current_navigation','reference_stale':False}
            if not layers.decision.get('interaction_comparison'):
                fields.update(start=list(map(float,start[:2])),before_path=current,
                    before_length_m=length if np.isfinite(length) else None)
            layers.decision={**layers.decision,**fields}
        return length

    def refresh_passage_reference(self,layers,start,endpoint,now):
        """Keep interaction evidence immutable while refreshing the live reference."""
        previous=layers.decision or {}
        comparison=previous.get('interaction_comparison')
        if comparison is None:
            comparison=copy.deepcopy({k:previous[k] for k in ['start','before_path','before_length_m',
                'after_path','after_length_m','decision_time_s','box_id'] if k in previous})
        layers.decision={**previous,'kind':'navigate','reason':'observed_passage_navigation',
            'interaction_comparison':comparison}
        return self.refresh_reference(layers,start,endpoint,now)

    def reconsider(self,layers,start,goal,endpoint,now):
        """Refresh the displayed reference and propose materially better goals."""
        p=layers.planner;length=self.refresh_reference(layers,start,endpoint,now)
        gain=local_unknown(layers.frontier_grid(),endpoint,radius=.8)*p.resolution**2
        candidate,new_endpoint=self.decide(layers,start,goal)
        if candidate.kind in ['navigate','push']:
            return {'reason':'task_route_became_available','candidate_kind':candidate.kind,'candidate_endpoint':list(goal)}
        if candidate.kind!='explore' or np.linalg.norm(np.asarray(new_endpoint)-endpoint)<.50:return None
        current_details=getattr(layers,'decision',None) or {}
        current_path=current_details.get('reference_path',current_details.get('before_path',[]))
        before=length+1.25*np.linalg.norm(np.asarray(endpoint)-goal)-.8*gain+self.initial_turn_cost(layers,start,current_path)
        detail=candidate.explanation
        after=detail['before_length_m']+1.25*np.linalg.norm(np.asarray(new_endpoint)-goal)-.8*detail['information_gain_m2']+detail.get('initial_turn_cost_m',0.)
        improved=not np.isfinite(before) or before-after>max(.75,.15*max(before,1.))
        if improved:
            return {'reason':'better_observed_frontier','candidate_endpoint':list(new_endpoint),
                    'previous_cost':float(before) if np.isfinite(before) else None,'candidate_cost':float(after)}
        return None

    def reached_frontier(self,xy,observed_count):
        self.visited[self.key(xy)]=int(observed_count)

    @staticmethod
    def execution_failure_reason(tracking):
        if not tracking.get('needs_replan'):
            return None
        if tracking.get('staging_phase')=='staging_failed':
            return 'staging_failed'
        if tracking.get('observation_timeout_or_blocked') and not tracking.get('recovering_buffer'):
            return 'no_turn_placement' if tracking.get('sharp_turn_space_unavailable') else 'no_safe_observation_motion'
        if int(tracking.get('blocked_ticks',0))>30:
            return 'no_measured_translation' if tracking.get('execution_stalled') else 'controller_motion_blocked'
        return None

    def consume_execution_failure(self,xy,observed_count,tracking):
        """Skip this frontier until more space has been observed."""
        reason=self.execution_failure_reason(tracking)
        if reason is None:return None
        self.reached_frontier(xy,observed_count)
        return {'frontier':list(map(float,xy[:2])),'reason':reason,
            'controller':tracking.get('controller'),'blocked_ticks':int(tracking.get('blocked_ticks',0)),
            'observed_count':int(observed_count),
            **({'staging_failure_reason':tracking.get('staging_failure_reason')} if reason=='staging_failed' else {})}

    @staticmethod
    def key(xy):return tuple(np.rint(np.asarray(xy[:2])/.40).astype(int))

    def task_decision(self,layers,start,goal):
        """A geometric box-free path alone is not an executable task plan."""
        p=layers.planner
        with layers.global_planning() as boxes:
            # Unknown cells stay blocked even in the box-free hypothesis.
            optimistic=p.path(start,goal,[])
            if optimistic:
                if not boxes:
                    # With no tracked boxes the optimistic, direct and
                    # configure_route queries use the identical observed map.
                    # Reuse this call's checked path; never cache across scans.
                    # Preserve configure_route's empty-box passage reset and
                    # the ordinary planner's complete decision explanation.
                    if hasattr(p,'active_passages'):p.active_passages={}
                    length=p.length(start,optimistic)
                    reason=('ordinary_path_available' if length<=p.detour_ratio*length+.5
                            else 'no_feasible_push_use_detour')
                    finite_length=float(length) if math.isfinite(length) else None
                    details={'start':list(map(float,start)),'goal':list(map(float,goal)),
                        'before_path':optimistic,'without_boxes_path':optimistic,
                        'before_length_m':finite_length,'without_boxes_length_m':finite_length,
                        'candidate_count':0,'cost_formula':'approach + 2.5 * push_distance + remaining_route',
                        'map_source':'static_prior_plus_current_obstacles','kind':'navigate','reason':reason}
                    decision=BoxDecision('navigate',reason,optimistic,explanation=details)
                else:
                    decision=p.decide(start,goal,boxes)
                if decision.kind!='failed':
                    decision.explanation.update(map_source='online_lidar_observed_cells_only',
                        requested_goal=list(map(float,goal)),goal_observed=True)
                    if decision.kind=='push':
                        box=next(b for b in boxes if b.id==decision.push.box_id)
                        passage=dict(p.active_passages[box.id])
                        passage['source']='observed_box_free_route'
                        axis=np.asarray(passage['axis'],float);axis/=np.linalg.norm(axis)
                        # Orient the crossing toward the original task goal.
                        if np.dot(np.asarray(goal)-passage['center'],axis)<0:axis=-axis
                        passage['axis']=axis.tolist()
                        passage['boundary']=float(np.dot(passage['center'],axis))
                        p.passages[box.id]=passage;p.active_passages[box.id]=passage
                    return decision
        return None

    def available_frontier_cells(self, layers, grid, start, cells):
        now = float(getattr(layers.planner, 'control_time', getattr(layers, 'now', 0.)))
        observed_count = int(layers.observed.sum())
        for cell in cells:
            xy = np.asarray(grid.cell_to_world(cell))
            if np.linalg.norm(xy - start) < .45:
                continue
            key = self.key(xy)
            if any(now < until and np.linalg.norm(xy - point) < .50 for point, until in self.deferred.values()):
                continue
            if key in self.visited and observed_count - self.visited[key] < 30:
                continue
            yield cell

    def frontier_choices(self, layers, grid, start, goal, boxes, viewpoints, *, max_goal_distance=None):
        p = layers.planner
        proposals = {}
        for cell, boundary in viewpoints:
            xy = np.asarray(grid.cell_to_world(cell))
            remaining = np.linalg.norm(xy - goal)
            if max_goal_distance is not None and remaining >= max_goal_distance:
                continue
            gain = local_unknown(grid, xy, radius=.8) * p.resolution**2
            score = np.linalg.norm(xy - start) + 1.25 * remaining - .8 * gain
            proposals[self.key(xy)] = (score, xy, gain, boundary)

        choices = []
        for _, xy, gain, boundary in sorted(proposals.values(), key=lambda entry: entry[0])[:32]:
            path = p.path(start, xy, boxes)
            if path:
                cost = (p.length(start, path) + 1.25 * np.linalg.norm(xy - goal) - .8 * gain
                        + self.initial_turn_cost(layers, start, path))
                choices.append((cost, xy, gain, path, boundary))
                if len(choices) >= 8:
                    break
        return choices

    def decide(self,layers,start,goal):
        self.selection_count+=1
        task_decision=self.task_decision(layers,start,goal)
        if task_decision is not None:return task_decision,tuple(goal)
        return self.frontier_decision(layers, start, goal)

    def frontier_decision(self, layers, start, goal, *, max_goal_distance=None):
        """Pick a walking observation pose with every mapped box kept in place."""
        p = layers.planner
        with layers.global_planning() as boxes:
            grid = layers.frontier_grid()
            blocked=p.blocked(boxes);safe=~blocked
            if not safe.any():return BoxDecision('wait','insufficient_observed_space'),None
            # Observed-only A* forbids diagonal corner cuts, so its reachable
            # cells have the same components as four-connected free space.
            # Label once instead of exhausting the same island for every
            # disconnected frontier candidate (especially after a map change).
            components,_=label(safe)
            start_cell=p.cell(start)
            component=components[start_cell] if p.valid_cell(start_cell) else 0
            choices = []
            if component:
                reachable = components == component
                sampled = []
                for frontier in SemanticVoronoiGraph(grid).update().frontiers:
                    cells = [cell for cell in frontier.cells if reachable[cell]]
                    sampled.extend(cells[::max(1, len(cells) // 16)])
                available = self.available_frontier_cells(layers, grid, start, sampled)
                viewpoints = ((cell, None) for cell in available)
                choices = self.frontier_choices(layers, grid, start, goal, boxes, viewpoints, max_goal_distance=max_goal_distance)
                if not choices:
                    perimeter = np.argwhere(reachable & binary_dilation(~reachable))
                    available = self.available_frontier_cells(layers, grid, start, perimeter)
                    viewpoints = _frontier_viewpoints(grid, reachable, available, layers.local_radius)
                    choices = self.frontier_choices(layers, grid, start, goal, boxes, viewpoints, max_goal_distance=max_goal_distance)
            if not choices:
                return BoxDecision('wait','no_reachable_observed_frontier',explanation={
                    'kind':'wait','reason':'no_reachable_observed_frontier','start':list(map(float,start)),'goal':list(map(float,goal)),
                    'observed_cells':int(layers.observed.sum())}),None
            cost, xy, gain, path, boundary = min(choices, key=lambda entry: entry[0])
            self.last_frontier = tuple(xy)
            details={'kind':'explore','reason':'goal_not_connected_in_observed_map',
                'start':list(map(float,start)),'goal':list(map(float,goal)),
                'frontier_goal':xy.tolist(),'before_path':path,'before_length_m':p.length(start,path),
                'information_gain_m2':gain,'candidate_count':len(choices),'frontier_cost':float(cost),
                'initial_turn_cost_m':self.initial_turn_cost(layers,start,path),
                'map_source':'online_lidar_observed_cells_only',
                'goal_observed':bool(p.valid_cell(p.cell(goal)) and grid.observed[p.cell(goal)])}
            if boundary is not None:
                details['observation_boundary'] = list(grid.cell_to_world(boundary))
            return BoxDecision('explore','goal_not_connected_in_observed_map',path=path,explanation=details),tuple(xy)
