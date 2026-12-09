import fcntl, json, os, sys
from pathlib import Path
for key in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy'):
    os.environ.pop(key, None)
os.environ['NO_PROXY'] = os.environ['no_proxy'] = '*'
sys.path.insert(0, '/inspire/hdd/global_user/260108540212/qzcli')
from qzcli.api import QzAPI

root = Path(__file__).resolve().parent
workspace = 'ws-6040202d-b785-4b37-98b0-c68d65dd52ce'
project = 'project-0d19763a-9ba3-4e4d-91c0-0ae7266b2e3a'
group = 'lcg-cd05d6f9-913c-4665-a11f-1c01a97eb954'
name = 'qwen-pretrain-cu128-env-1209'
image = 'image-73ee1901-8767-48c4-b8c8-3f200980fd4a'
image_url = 'docker.sii.shaipower.online/inspire-studio/jagg-grpo-cu128:torch2.9.1-fa2.8.3-cu128-sm89-sm90-global-20261025'

def record(filename, obj):
    p = root / filename
    t = p.with_suffix('.tmp')
    t.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    t.replace(p)

with (root / 'create.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    api = QzAPI()
    found = []
    for page in range(1, 101):
        rows = api.list_notebooks_with_cookie(workspace, '', page=page, page_size=100).get('list', [])
        found.extend(x for x in rows if x.get('name') == name)
        if len(rows) < 100: break
    if len(found) > 1: raise RuntimeError('Duplicate devbox names; reconcile manually')
    if found:
        ident = found[0]['notebook_id']
    else:
        if (root / 'create-intent.json').exists():
            raise RuntimeError('Previous creation intent exists; reconcile before retry')
        specs = api._request_v2('resource-price','GetLogicComputeGroupResourceSpecPrices',
            dict(workspace_id=workspace, project_id=project, logic_compute_group_id=group,
                 task_priority=4, schedule_config_type=1))['lcg_resource_spec_prices']
        spec = next(x for x in specs if x['gpu_count'] == 1 and x['gpu_info']['gpu_type'] == 'NVIDIA_4090_48G')
        price = dict(cpu_count=spec['cpu_count'], gpu_count=1, gpu_type=spec['gpu_info']['gpu_type'],
                     memory_size_gib=spec['memory_size_gib'], quota_id=spec['quota_id'], logic_compute_group_id=group)
        payload = dict(name=name, workspace_id=workspace, project_id=project, logic_compute_group_id=group,
            quota_id=spec['quota_id'], cpu_count=spec['cpu_count'], gpu_count=1,
            memory_size=spec['memory_size_gib'], shared_memory_size=32, mirror_id=image, mirror_url=image_url,
            runtime='standard', server_type='NOTEBOOK', flatten_mode='FLATTEN_OFF', task_priority=4,
            auto_stop=False, allow_ssh=False, resource_spec_price=price)
        record('create-intent.json', payload)
        response = api._request_v2('notebook','CreateNotebook',payload, referer_path='/notebooks')
        record('create-receipt.json', response)
        ident = response.get('notebook_id') or response.get('id')
        if not ident: raise RuntimeError('Create response lacks notebook ID; reconcile before retry')
    live = api._request_v2('notebook', 'GetNotebook', {'notebook_id': ident})
    record('devbox.json', {'notebook_id':ident,'name':name,'workspace_id':workspace,
                            'project_id':project,'compute_group_id':group,'status':live.get('status')})
    print(json.dumps({'notebook_id':ident,'status':live.get('status'), 'project':live.get('project'),
                      'start_config':live.get('start_config')},ensure_ascii=False))
