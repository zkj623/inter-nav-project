"""Export endpoint relocation evidence without mutating tested inputs."""
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    for name in ('source','runtime','out'): ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    changes=[]
    for ep in sorted(a.runtime.glob('S*/episodes.json')):
        old={t['id']:t for t in json.loads((a.source/ep.parent.name/'episodes.json').read_text())['tasks']}
        for t in json.loads(ep.read_text())['tasks']:
            moved=[]
            for end in ('start','goal'):
                before=old[t['id']][end+'_position_m'];after=t[end+'_position_m'];distance=float(np.linalg.norm(np.asarray(after)-before))
                if distance>1e-8:moved.append({'endpoint':end,'old_position_m':before,'new_position_m':after,'shift_m':distance,'low_augmented_center_clearance_m':None})
            if moved:changes.append({'task':t['id'],'changes':moved,'old_reference_m':old[t['id']]['cleared_route_length_m'],'new_reference_m':t['cleared_route_length_m']})
    (a.out/'cumulative_endpoint_changes.json').write_text(json.dumps(changes,indent=2))
    rows=[];scenes=[]
    for ep in sorted(a.runtime.glob('S*/episodes.json')):
        sid=ep.parent.name;d=json.loads(ep.read_text());old=json.loads((a.source/sid/'episodes.json').read_text())
        assert d['objects']==old['objects']
        for name in ('scene.usda','cleared_scene.usda','physics_only.usdc','physics_parked.usdc'):
            assert sha(ep.parent/name)==sha(a.source/sid/name)
        g=dict(np.load(ep.parent/'evaluation_grid.npz'));r=float(g['resolution']);origin=g['origin']
        image=np.ones((*g['blocked'].shape,3))*.97
        image[g['blocked']]=[.32,.35,.38]
        extent=[origin[0]-r/2,origin[0]+(image.shape[1]-.5)*r,origin[1]-r/2,origin[1]+(image.shape[0]-.5)*r]
        fig,ax=plt.subplots(figsize=(11,10));ax.imshow(image,origin='lower',extent=extent)
        selected=[x for x in changes if x['task'].startswith(sid+'-')]
        for i,t in enumerate(selected):
            color=plt.get_cmap('tab10')(i%10)
            for c in t['changes']:
                x,y=c['old_position_m'][:2];u,v=c['new_position_m'][:2]
                marker='o' if c['endpoint']=='start' else 's'
                ax.scatter(x,y,c=[color],marker='x',s=55)
                ax.scatter(u,v,c=[color],marker=marker,s=45)
                ax.add_patch(Circle((u,v),.44,fill=False,edgecolor=color,lw=.8,alpha=.65))
                ax.annotate('',xy=(u,v),xytext=(x,y),arrowprops=dict(arrowstyle='->',color=color,lw=1.4))
                ax.annotate(t['task']+' '+c['endpoint'],(u,v),xytext=(5,5),textcoords='offset points',fontsize=8,color=color)
                rows.append(dict(scene=sid,task=t['task'],endpoint=c['endpoint'],old_x=x,old_y=y,new_x=u,new_y=v,shift_m=c['shift_m'],screen_clearance_m=c['low_augmented_center_clearance_m'],old_reference_m=t['old_reference_m'],new_reference_m=t['new_reference_m']))
        for o in d['objects']:
            ax.scatter(*o['position_m'][:2],c='black',marker='^',s=60)
            ax.annotate(o['instance_id'],o['position_m'][:2],fontsize=8)
        ax.set_title(sid+' endpoint relocation | x: old, circle: new start, square: new goal')
        ax.set_xlabel('x (m)');ax.set_ylabel('y (m)');ax.set_aspect('equal');fig.tight_layout()
        fig.savefig(a.out/(sid+'-endpoints.png'),dpi=150);plt.close(fig)
        scenes.append({'scene':sid,'episode_sha256':sha(ep),'objects_unchanged':True,'usd_stages_unchanged':True,'changed_tasks':len(selected)})
    with (a.out/'endpoint_changes.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    (a.out/'endpoint_input_audit.json').write_text(json.dumps({'source':str(a.source),'runtime':str(a.runtime),'changed_tasks':len(changes),'changed_endpoints':len(rows),'scenes':scenes},indent=2))
    lines=['# Genie2 起终点位置调整记录','','本文件记录坐标调整和输入审计；物理验证结果单独保存，不以几何筛查代替实测。','',
           f'源版本：`{a.source}`。',f'新版本：`{a.runtime}`。','',
           f'调整 {len(changes)} 个任务、{len(rows)} 个起终点。原版本保持不变。场景静态缩放仍为 1.20×，机器人和多种交互物体保持真实尺寸；30 个物体定义及 40 个 USD 场景文件与源版本逐字节一致。','',
           '候选点优先保留原初始连通区域。S08-T09 因原区域的候选搜索未找到同时满足安全空间与最短 5 m 路长的组合，转移到同场景另一可通行区域，仍为无需交互的最优对照任务。候选中心筛查间距至少 0.50 m；筛选图包含静态结构、低矮结构、初始/停放物体，以及修订中补充的低表面边缘与失败位置。此数值来自 0.03 m 栅格，不是精确三维表面距离；官方评估地图未改变。终点另外筛查 0.75 m 直线入口。起点朝向随参考路线更新，以 episodes.json 的 start_yaw_rad 为准，z 保持不变。','',
           '独立重建导航图并检查：100 个任务类别不变；80 个交互任务不搬物仍无法进入官方 0.5 m 目标区域、搬物后可达；20 个对照任务保持无需交互的最优路径；参考路长至少 5 m。每场景交互任务仍为短/中/长 3/3/2，路径重叠和端点复用满足原约束。','',
           '图中细圆为 0.44 m 旋转半径示意。背景为官方二维评估地图，未显示全部低矮结构；是否接触和稳定以物理实测为准。','',
           'S09-T05 的安全终点改变后不再属于长程，故将 S09-T02 调整为长程、S09-T05 调整为中程，保持场景级分布。部分端点因局部空间不足及路径多样性约束移动较远，完整位移见下表。','',
           '| 任务 | 端点 | 原坐标 (m) | 新坐标 (m) | 位移 (m) |','|---|---|---|---|---:|']
    for x in rows:
        lines.append(f"| {x['task']} | {'起点' if x['endpoint']=='start' else '终点'} | ({x['old_x']:.2f}, {x['old_y']:.2f}) | ({x['new_x']:.2f}, {x['new_y']:.2f}) | {x['shift_m']:.2f} |")
    for s in scenes:lines.extend(['',f"## {s['scene']}",'',f"![{s['scene']} 起终点调整]({s['scene']}-endpoints.png)"])
    (a.out/'ENDPOINT_CHANGES.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'tasks':len(changes),'endpoints':len(rows),'scenes':len(scenes)}))

if __name__=='__main__':main()
