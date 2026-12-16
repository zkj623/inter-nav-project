"""Refresh endpoint review statistics and make the viewer work from file://."""
import argparse, json
from pathlib import Path

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();r=a.out
    data=json.loads((r/'viewer_data.json').read_text());scenes=data['scenes'];tasks=[t for s in scenes for t in s['tasks']]
    for scene in scenes:
        scene['layout_topology']['task_component_count']=len({t[e+'_component'] for t in scene['tasks'] for e in ('initial_start','initial_goal')})
    (r/'viewer_data.json').write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
    required=[t for t in tasks if t['class']=='interaction_required'];audit=json.loads((r/'scaling_validation.json').read_text())
    geometry={'passed':audit['passed'],'multi_relocation_tasks':sum(t['minimum_relocations_in_optimistic_model']>=2 for t in required),'required_path_range_m':[min(t['cleared_route_length_m'] for t in required),max(t['cleared_route_length_m'] for t in required)],'scope':'Independent geometric audit only; endpoint physics status is in protocol.json.'}
    coverage={}
    for s in scenes:
        for i,o in enumerate(s['objects']):
            c=coverage.setdefault(o['asset_id'],{'name':o['name'],'scenes':[],'tasks_using_object_in_one_recorded_relocation_witness':[]})
            if s['id'] not in c['scenes']:c['scenes'].append(s['id'])
            c['tasks_using_object_in_one_recorded_relocation_witness'] += [t['id'] for t in s['tasks'] if i in t.get('optimistic_relocation_subset',[])]
    assert len(scenes)==10 and len(tasks)==100 and len(coverage)==15
    for name,value in [('geometry_validation.json',geometry),('coverage.json',coverage)]:
        (r/name).write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')
    (r/'layout_validation.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    (r/'task_diversity.json').write_text(json.dumps({'scenes':{s['id']:s['task_diversity'] for s in scenes}},indent=2),encoding='utf-8')
    js=(r/'viewer.js').read_text()
    js='\n'.join(line for line in js.splitlines() if 'if(s.floor_support_revision)' not in line)
    js=js.replace("s.physics_validation==='passed_initial_passive_settling'","['passed_initial_passive_settling','passed_initial_and_parked_passive_settling'].includes(s.physics_validation)").replace('初始静置测试：','初始及停放静置测试：')
    assert 'BENCHMARK_REVIEW_DATA' not in js
    for name in ('viewer_data.json','geometry_validation.json','coverage.json'):
        old="fetch('"+name+"').then(r=>r.json())";assert old in js;js=js.replace(old,"loadJson('"+name+"')")
    js="const loadJson=name=>window.BENCHMARK_REVIEW_DATA && window.BENCHMARK_REVIEW_DATA[name] ? Promise.resolve(window.BENCHMARK_REVIEW_DATA[name]) : fetch(name).then(r=>r.json());\n"+js
    (r/'viewer.js').write_text(js,encoding='utf-8')
    payload={'viewer_data.json':data,'geometry_validation.json':geometry,'coverage.json':coverage}
    inline='<script>window.BENCHMARK_REVIEW_DATA='+json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')+';</script>\n'
    html=(r/'index.html').read_text();tag='<script src="viewer.js"></script>';assert tag in html and 'BENCHMARK_REVIEW_DATA' not in html
    (r/'index.html').write_text(html.replace(tag,inline+tag),encoding='utf-8')
    print('Viewer refreshed: 100 tasks, 15 object types, direct local-file loading')

if __name__=='__main__':main()
