"""Produce one immutable result table and paired roomwise comparisons. No imputation or threshold changes."""
from vcommon import *
from collections import Counter
import itertools
conditions=['prior','base','once','servo']
labels={'prior':'一步前瞻','base':'头部定位基线','once':'双腕单次更新','servo':'双腕连续伺服','bound':'头部定位与间距约束','guard':'双腕伺服与间距约束','once2':'单次更新复测','servo2':'连续伺服复测'}
def vmedian(x,field,absolute=True):
    z=[float(r[field])for r in x if r.get(field)not in ('',None)]
    if not z:return None
    return float(np.median(np.abs(z)if absolute else z))
def vmean(x,field):
    z=[float(a[field])for a in x if a.get(field)not in ('',None)]
    return float(np.mean(np.abs(z))) if z else None
def matched(t,order,field,ref,control):
    vals=[int(t[control,room,d][field])-int(t[ref,room,d][field])for room,d in order]
    if field=='affected_left_outer':vals=[-k for k in vals]
    roomdiff=[sum(z for z,(k,_)in zip(vals,order)if k==a)for a in rooms]
    abs_sum=abs(sum(roomdiff))
    prob=sum(abs(sum(i*j for i,j in zip(signs,roomdiff)))>=abs_sum for signs in itertools.product([-1,1],repeat=4))/16.
    return dict(before=ref,after=control,metric=field,better=vals.count(1),worse=vals.count(-1),matched=vals.count(0),
         net_better=sum(vals),by_room=','.join(str(v)for v in roomdiff),room_sign_flip_p=prob)
def assemble(dst):
    specs=read(V/'protocol/study.json');d=read(V/'protocol/layouts.json')
    assert specs['layout']==sha(V/'protocol/layouts.json') and specs['cases']==sha(V/'protocol/cases.csv')
    cases=rows(V/'protocol/cases.csv')
    assert len(cases)==32
    t={};allrows=[];signals=[];tracks=[];outer=[];contactpath=[];widths=[]
    for c in cases:
        m,direction,tid=[c[name]for name in ('variant','sign','task')]
        mode=m+'_'+direction
        hits=[p for p in (V/'runs').glob(mode+'_'+tid.lower().replace('-','')+'_*')if (p/'audit.json').exists()]
        assert len(hits)==1,(m,direction,tid)
        root=hits[0];job=root.name
        r=read(V/'records'/(job+'.json'))
        assert r['method']==m and r['direction']==direction and r['task']==tid
        assert r['plan']==c['plan']and r['recipe']==c['config'] and r['score_sha']==sha(root/'summary.json')
        assert sha(root/'vision_trace.jsonl')==r['camera_log_sha']
        cpu=read(V/'eval/cpu'/(job+'.json'))
        assert cpu['score_sha']==r['score_sha']and cpu['calls']==r['calls']
        r.update(cpu_max_rad=cpu['max_rad'],cpu_mean_rad=cpu['mae_rad'],cpu_changed=len(cpu['differing_gate_calls']),
              cpu_trim_difference_mm=cpu['trim_gap_mm'])
        detail=read(V/'eval/outer'/(job+'.json'))
        assert detail['source']==r['result_sha']and detail['trigger_left_outer']==r['affected_left_outer']
        outer.append(detail)
        local=rows(V/'eval/outer'/(job+'.csv'))
        contactpath.extend(local)
        r.update(outer_witness_frames=detail['sampled_witness_frames'],left_surface_mm=detail['measured_max_basket_mm'],
            left_surface_p95_mm=detail['p95_basket_mm'],outer_hold_fraction=detail['left_outer_hold_fraction'],
            left_peak_force_N=detail['left_outer_peak_N'])
        r.update(span_armed_calls=0,span_activated_calls=0,max_span_trim_mm=0.,peak_span_rate_mm=0.,span_center_shift_mm=None,
                 min_span_before_mm=None,min_span_after_mm=None)
        if m in ('bound','guard'):
            tr=[json.loads(x)['registration']['span']for x in (root/'vision_trace.jsonl').read_text().splitlines()]
            assert len(tr)==r['calls'] and all(v['goal_mm']==395. for v in tr)
            assert all(v['max_extra_mm']<=6.001 and v['rate_max_mm']<=.4001 for v in tr)
            active=[a for a in tr if a['armed']]
            r.update(span_armed_calls=len(active),span_activated_calls=sum(v['max_extra_mm']>.00001 for v in tr),
               max_span_trim_mm=max(v['max_extra_mm']for v in tr),peak_span_rate_mm=max(v['rate_max_mm']for v in tr),
               span_center_shift_mm=max(v['peak_center_change_mm']for v in tr),
               min_span_before_mm=min((a['min_command_before_mm']for a in active),default=None),
               min_span_after_mm=min((a['min_command_after_mm']for a in active),default=None))
            for i,v in enumerate(tr):widths.append(dict(job=job,k=i,**v))
        k=m,tid,direction
        assert k not in t
        t[k]=r
        allrows.append(r)
        rec=read(root/'summary.json');folder=root/'trials'/rec['trial']
        assert sha(folder/'result.json')==r['result_sha']
        # Physical force samples; no rerender or interpolation.
        for a in read(folder/'samples.json'):
            forces=[sum(v for k,v in a['finger_forces'].items()if k.startswith('gripper_'+tag+'_'))for tag in ('l_inner','l_outer','r_inner','r_outer')]
            tracks.append(dict(job=job,t=round(a['t'],4),lift_cm=round(a['lift_m']*100.,4),
                tilt_deg=round(a['tilt_deg'],4),L_inner_N=round(forces[0],5),L_outer_N=round(forces[1],5),
                R_inner_N=round(forces[2],5),R_outer_N=round(forces[3],5),pads=sum(z>=.5 for z in forces),
                mesh_mm=round(a['max_contact_surface_error_m']*1000.,5),joint_err_rad=round(a['max_tracking_error_rad'],6)))
        if m in ('once','servo','guard','once2','servo2'):
            seq=rows(V/'records'/(job+'.csv'))
            assert len(seq)==r['calls']
            signals.extend(seq)
    order=list(itertools.product(rooms,'fr'))
    groups=[];pairs=[];deltas=[]
    for m in conditions:
        for name in ('all','f','r','left','right'):
            subset=[a for a in allrows if a['method']==m and (name=='all'or a['direction']==name or
                (name=='left'and a['requested_y_mm']>0)or(name=='right'and a['requested_y_mm']<0))]
            assert len(subset)==(8 if name=='all'else 4)
            groups.append(dict(method=m,label=labels[m],layout=name,n=len(subset),
               **{k:sum(v[k]for v in subset)for k in ['passed','strict','terminal','calls','steps','truncated','extra_points','nonhand','affected_left_outer','any_surface_violation','moved_after_contact','wrist_queries','wrist_moving','cpu_changed']},
               outer_witness_n=sum(v['outer_witness_frames']>0 for v in subset),
               median_left_surface_mm=vmedian(subset,'left_surface_mm'),
               mean_left_surface_mm=vmean(subset,'left_surface_mm'),max_left_surface_mm=max([float(x['left_surface_mm'])for x in subset if x['left_surface_mm']is not None]or[0.]),
               first_bilateral_n=sum(x['first_bilateral_s']!=''for x in subset),
               first_bilateral_y_mae=vmean(subset,'first_bilateral_midpoint_dy_mm'),
               first_bilateral_y_median_abs=vmedian(subset,'first_bilateral_midpoint_dy_mm'),
               first_bilateral_planar_mean=vmean(subset,'first_contact_center_mm'),
               head_y_mae=vmean(subset,'signed_error_y_mm'),wrist_y_mae=vmean(subset,'wrist_error_mm'),
               final_target_y_mae=vmean(subset,'final_command_error_mm'),mean_peak_cm=100*np.mean([a['peak_m']for a in subset]),
               median_surface_mm=vmedian(subset,'max_contact_mm'),median_observation_ms=vmedian(subset,'camera_median_ms'),
               cpu_max_rad=max(z['cpu_max_rad']for z in subset)))
    for room,sign in order:
        a=[t[m,room,sign]for m in conditions]
        assert len(set(r['plan']for r in a))==len(set(r['scene']for r in a))==1
        pair=dict(task=room,direction=sign,x_mm=a[0]['requested_x_mm'],y_mm=a[0]['requested_y_mm'])
        for rec in a:
            for k in ('job','passed','strict','terminal','peak_lift_mm','left_surface_mm','affected_left_outer','any_surface_violation','max_contact_mm','signed_error_y_mm','wrist_error_mm','first_bilateral_midpoint_dy_mm','first_contact_center_mm','final_trim_mm','failure'):
                pair[rec['method']+'_'+k]=rec[k]
        pair['plan']=a[0]['plan'];pair['scene']=a[0]['scene']
        pairs.append(pair)
    for x,y in [('base','servo'),('base','once'),('once','servo'),('prior','servo'),('prior','base'),
                ('base','bound'),('base','guard'),('servo','guard'),('bound','guard'),('once','guard'),('once2','servo2'),('once','once2'),('servo','servo2')]:
        if x not in conditions or y not in conditions:continue
        for field in ('strict','passed','terminal','affected_left_outer'):
            deltas.append(matched(t,order,field,x,y))
    assert len(t)==32
    dst.mkdir()
    for name,vals in [('trials',allrows),('methods',groups),('paired',pairs),('contrasts',deltas),('wrist',signals),('physics',tracks),('left_outer',outer),('left_contact',contactpath)]:table(dst/(name+'.csv'),vals)
    print('total',len(allrows),'signals',len(signals),'forces',len(tracks))
    for g in groups:
        if g['layout']=='all':print(g)
if __name__=='__main__':assemble(V/'eval'/sys.argv[1])
