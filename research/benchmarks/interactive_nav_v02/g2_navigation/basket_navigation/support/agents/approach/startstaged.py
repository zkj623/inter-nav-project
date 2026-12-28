from bk_staged import *
def try_one(ctx,track,heading,tag,advance,proof):
    s,g,req,occ,free,bank,skill,extra=ctx
    c=np.array(track['xy']);theta=track['yaw'];asset=track['asset']
    start=np.array(req['start_position_m'][:2]);goal=np.array(req['goal_position_m'][:2])
    yaw=math.degrees(req['start_yaw_rad'])
    d=rot(heading)[:,0];offset=rot(heading)@np.asarray(skill['object_position'][:2])
    pick=c-offset;approach=pick-d*.18
    stow=rotate(bank['rest'],heading);first=rotate(bank['rest'],yaw)
    turn=np.zeros_like(stow)
    diff=head(heading-yaw)
    for a in np.linspace(yaw,yaw+diff,1+max(2,int(abs(diff)/3))):turn|=rotate(bank['rest'],a)
    arc=rotate(bank['lean'],heading);fold=rotate(bank['fold'],heading);arms=rotate(bank['open'],heading)
    loaded=loaded_envelope(rotate(bank['high'],heading),offset,theta)
    def free_for(m):return free&~dilated(occ,m)
    def raw(m):return stamp(free_for(m),masks(theta,[m],1,0.)[0],g,c)
    initial=raw(first);rotate_room=raw(turn)
    seeds=stow,arms,fold
    room=[free_for(v)for v in seeds]
    wide,opened,expand=room
    initial_masks=masks(theta,seeds,1,0.)
    ingress,open_area,bays=[stamp(w,k,g,c)for w,k in zip(room,initial_masks)]
    carry=free_for(loaded);reach=free_for(arc)
    a=s.cell(start);b=s.cell(approach);p=s.cell(pick);final=s.cell(goal)
    assert np.allclose(start,proof['from_xy']) and np.allclose(advance,proof['to_xy']) and proof['lower_bound_m']>.005
    assert abs(proof['heading_deg']-yaw)<1e-5 and initial[s.cell(advance)]
    screen=dict(task=req['id'],key=track['track'],orientation=tag,heading=heading,initial=int(initial[s.cell(advance)]),approach=int(open_area[b]),near=int(valid(opened,line(g,approach,pick-approach))),reach=int(reach[p]),load=int(carry[p]),goal=int(wide[final]),turn=0,bay=0,tested=0,exits=0,choice=None)
    needed=['initial','approach','near','reach','load','goal']
    if not all(screen[z]for z in needed):return screen,None
    start_zone=component(initial,s.cell(advance))
    from_arm=component(open_area,b)
    common=start_zone&rotate_room
    labels=cv2.connectedComponents(ingress.astype('u1'),connectivity=4)[1]
    reachable=np.isin(labels,np.unique(labels[common]))&ingress
    if not reachable.any():return screen,None
    screen['turn']=1
    site=approach_bay(g,reachable,from_arm,bays,approach)
    if site is None:return screen,None
    screen['bay']=1
    point_turn=pick_turn(s,advance,site,initial,ingress,rotate_room)
    body=component(carry,p)
    clear=ndi.distance_transform_edt((wide&reach&carry))*.03
    guard=masks(theta,seeds,extra,7.)
    candidates=np.argwhere(body&reach&wide)
    step=(candidates-np.array(p))[:,::-1]*P
    cost=np.linalg.norm(step,axis=1)
    ok=(cost>=.15)&(cost<=1.65)
    candidates=candidates[ok];step=step[ok];cost=cost[ok]
    if not len(step):return screen,None
    rank=cost-.16*np.minimum(clear[tuple(candidates.T)],.4)+.06*np.abs(step@d)/np.maximum(cost,1e-6)
    best=None;seen=set()
    for i in rank.argsort(kind='stable'):
        delta=step[i];trial=tuple(np.rint(delta/(P*2)).astype(int))
        if trial in seen:continue
        seen.add(trial)
        drop=pick+delta;landing=c+delta;back=approach+delta
        if not (0<=s.cell(landing)[0]<wide.shape[0]):continue
        screen['tested']+=1
        if not (body[s.cell(drop)] and wide[s.cell(back)] and reach[s.cell(drop)]):continue
        if not valid(carry,line(g,pick,delta)):continue
        last=after(room,g,guard,landing,drop,back,start,goal,None)
        if last is None:continue
        screen['exits']+=1
        quality=rank[i]+.08*last-.32*min(.26,clear[s.cell(drop)])
        if best is None or quality<best[0]:best=(quality,landing,drop,back,cost[i])
        if screen['exits']>=16:break
    if best is None:return screen,None
    _,landing,drop,back,distance=best
    planned=after(room,g,guard,landing,drop,back,start,goal,None,True)
    h1=simple(g,initial,advance,point_turn)
    h1['waypoints']=[start.tolist()]+h1['waypoints'];h1['length_m']+=float(np.linalg.norm(advance-start))
    h1['path']=[start.tolist(),((start+advance)*.5).tolist()]+h1['path']
    h1['start_mesh']=proof
    initial=initial.copy();initial[a]=proof['lower_bound_m']>.005
    assert valid(initial,line(g,start,advance-start))
    h1['margin_m']=min(proof['lower_bound_m'],h1.get('margin_m',1.));h2=simple(g,ingress,point_turn,site)
    extended=simple(g,open_area,site,approach);h3=planned['exit']
    layers=dict(origin=g,stowed=wide,opened=opened,fold=expand,rest=stow,arms=arms,expand=fold,first=initial,ingress=ingress,approach=open_area,turn=rotate_room,arc=reach,carry=carry)
    screen['choice']=distance
    result=dict(task=req['id'],scene=req['id'][:3],asset=asset,key=track['track'],pick=pick,expected_xy=c,object_yaw_deg=theta,base_yaw_deg=heading,stand=approach,unfold_xy=site,open_path=extended,turn=point_turn,orientation=tag,drop=drop,landing=landing,retreat=back,planned=planned,start=start,goal=goal,yaw_rad=req['start_yaw_rad'],entry=h1,ingress=h2,egress=h3,distance_m=distance,additional_cells=extra,source_views=track['measurement']['views'],spread_mm=track['pair_spread_mm'],physical_execution_authorized=False)
    return screen,(result,layers)
