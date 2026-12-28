"""Additional stowed base rotation and post-turn exit with full sweep gating."""
from bk_staged import *
def make_pivot(ctx,track,heading,stow,wide):
    s,g,req,occ,free,bank,skill,extra=ctx
    theta=track['yaw'];a=s.cell(req['start_position_m']);b=s.cell(req['goal_position_m'])
    if not wide[a]:return
    from_start=component(wide,a)
    order=[45,-45,90,-90,60,-60,30,-30,15,-15,75,-75,0,135,-135,180]
    if req.get('secondary'):
        order=[0,90,-90,180,-45,45,135,-135,60,-60,30,-30,15,-15,75,-75]
    # Probe world headings independent of episode annotations.
    for hd in (order if req.get('secondary') else sorted(order,key=lambda u: abs(head(u-heading)))):
        diff=head(hd-heading)
        if abs(diff)<.1:continue
        st=rotate(bank['rest'],hd);post=free&~dilated(occ,st)
        if not post[b]:continue
        reach=component(post,b)
        if not np.any(reach&from_start):continue
        sweep=stow.copy()
        for v in np.linspace(heading,heading+diff,1+max(2,math.ceil(abs(diff)/2.5))):
            sweep|=rotate(bank['rest'],v)
        sweep|=st
        turn=free&~dilated(occ,sweep)
        if not (turn&reach&from_start).any():continue
        guard=masks(theta,[st,sweep],extra,7.)
        return hd,dict(post_rest=st,post_room=post,post_sweep=sweep,post_turn=turn),guard

def with_pivot(room,origin,seeds,landing,drop,back,start,goal,params,build=False):
    rest,opened,fold=room
    st,op,sw=seeds
    hd,more,(kt,kr)=params
    depart=stamp(rest,st,origin,landing)
    open_map=stamp(opened,op,origin,landing)
    fold_map=stamp(fold,sw,origin,landing)
    target=stamp(more['post_room'],kt,origin,landing)
    turn=stamp(more['post_turn'],kr,origin,landing)
    a=point(origin,start);g=point(origin,goal);u=point(origin,back)
    if not (depart[a] and target[g] and open_map[u]):return None
    linked=component(depart,a)
    if not valid(opened,line(origin,drop,np.subtract(back,drop))):return None
    area=component(open_map,u)
    site=approach_bay(origin,linked,area,fold_map,back)
    if site is None:return None
    region=component(target,g)
    pivot=approach_bay(origin,linked,region,turn,site)
    if pivot is None:return None
    if not build:return float(np.linalg.norm(site-back)+.15*math.dist(pivot,site))
    return dict(retreat=np.asarray(back).tolist(),fold_xy=site.tolist(),
        to_fold=simple(origin,open_map,back,site),exit=simple(origin,depart,site,pivot),
        pivot= pivot.tolist(),exit_heading_deg=hd,after_turn=simple(origin,target,pivot,goal))

def replan_release(plan,where,observe,base,clearance=1):
    if 'exit_heading_deg' not in plan:return replan(plan,where,observe,base,clearance)
    assert sha(where)==plan['grid'] and observe['accepted']
    setup()
    q=observe['estimate'];assert q['asset']==plan['asset']=='basket_woven'
    with np.load(where) as f:
        origin=f['origin']
        more={k:f[k] for k in ('post_rest','post_room','post_sweep','post_turn')}
        seeds=[f[k] for k in ('rest','arms','expand')]
        room=[f[k] for k in ('stowed','opened','fold')]
    guard=masks(q['yaw'],[more['post_rest'],more['post_sweep']],clearance,0.)
    params=plan['exit_heading_deg'],more,guard
    candidate=with_pivot(room,origin,masks(q['yaw'],seeds,clearance,0.),q['xy'],base[:2],plan['retreat'],plan['start'],plan['goal'],params,True)
    if not candidate:return dict(found=False,reason='no guarded post-release pivot')
    # Reuse the exact original withdrawal and placement checks through the pivot.
    first=replan(dict(plan,goal=candidate['pivot']),where,observe,base,clearance)
    if not first['found']:return first
    first.update(**{k:candidate[k] for k in ('pivot','exit_heading_deg','after_turn')})
    return first



def terrain_pivot(plan,layers,ctx):
    """Where necessary, align wheels to the free lane before final approach."""
    from floor_paths import protected,turn_score,rugmargin,rugs
    s,g,req,occ,free,bank,skill,extra=ctx
    sid=s.room_id;hd=plan['base_yaw_deg']
    prev=plan['planned'];site=prev['fold_xy'];goal=plan['goal']
    wp=prev['exit']['waypoints']
    if not rugs(sid) or 'pivot' in prev or len(wp)<2 or rugmargin(sid,hd,wp)>.013:return
    angle=plan['object_yaw_deg'];xy=plan['landing']
    st=layers['rest'];km=masks(angle,[st],2,7.)[0]
    m=stamp(layers['stowed'],km,g,xy)
    a=point(g,site);b=point(g,goal)
    prior=component(protected(sid,g,m,hd,.015),a)
    if not prior.any() or prior[b]:return
    # A fixed goal lying on a raised plateau cannot be reached from
    # outside with a flat-only path. Do not change the goal or the scene.
    from floor_paths import tile_wheel_offsets
    for _,radius,poly,h in rugs(sid):
        if cv2.pointPolygonTest(poly.astype('f'),tuple(map(float,goal)),True)>.42 and cv2.pointPolygonTest(poly.astype('f'),tuple(map(float,site)),True)<-.42:return
    choices=sorted((0.,90.,180.,-90.,hd+15,hd-15,hd+30,hd-30,hd+45,hd-45,hd+60,hd-60),key=lambda v:abs(head(v-hd)))
    for u in dict.fromkeys(round(head(v),3) for v in choices):
        delta=head(u-hd)
        if abs(delta)<.2 or abs(delta)>95 or rugmargin(sid,u,[goal])<.012:continue
        sf=rotate(bank['rest'],u)
        room=free&~dilated(occ,sf)
        if not room[b]:continue
        end=component(protected(sid,g,stamp(room,masks(angle,[sf],2,7.)[0],g,xy),u,.015),b)
        if not (prior&end).any():continue
        sweep=st.copy()
        for w in np.linspace(hd,hd+delta,1+max(2,math.ceil(abs(delta)/2.5))):sweep|=rotate(bank['rest'],w)
        sweep|=sf
        turn=free&~dilated(occ,sweep)
        reg=prior&end&stamp(turn,masks(angle,[sweep],2,7.)[0],g,xy)
        ids=np.argwhere(reg)
        if not len(ids):continue
        pts=g+ids[:,::-1]*.03
        score=np.linalg.norm(pts-site,axis=1)+np.linalg.norm(pts-goal,axis=1)-np.minimum(.21,ndi.distance_transform_edt(reg)[reg]*.03)
        order=score.argsort()[:140]
        gaps,risks=turn_score(sid,pts[order],hd,u)
        if not np.any(gaps>.013):continue
        cost=score[order]+risks*2.-gaps
        cost[gaps<.013]=np.inf
        q=order[cost.argmin()];pivot=pts[q]
        try:
            way=simple(g,prior,site,pivot)
            final=simple(g,end,pivot,goal)
        except (AssertionError,ValueError):continue
        if min(rugmargin(sid,hd,way['waypoints']),rugmargin(sid,u,final['waypoints']))<.003:continue
        allowed=turn & prior & end
        center=np.zeros_like(allowed)
        r,c=ids[q];center[max(0,r-1):r+2,max(0,c-1):c+2]=True
        plan['exit_heading_deg']=u;plan['egress']=way
        prev.update(exit=way,pivot=pivot.tolist(),after_turn=final,exit_heading_deg=u)
        layers.update(post_rest=sf,post_room=room,post_sweep=sweep,post_turn=allowed&center)
        print('FLOOR_PIVOT',hd,u,flush=True)
        return
