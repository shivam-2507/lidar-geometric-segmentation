set -eu
mkdir -p .cache/voxel/toolkit
cd .cache/voxel/toolkit
python3 - <<'PY'
import json,hashlib,subprocess
url='https://developer.download.nvidia.com/compute/cuda/redist/'
data=json.loads(subprocess.check_output(['curl','-fsSL',url+'redistrib_12.9.1.json']))
for key in ('cuda_nvcc','cuda_cudart','cuda_cccl'):
 d=data[key]['linux-x86_64']
 subprocess.run(['curl','-fsSL','--retry','3',url+d['relative_path'],'-o',key+'.xz'],check=True)
 assert hashlib.sha256(open(key+'.xz','rb').read()).hexdigest()==d['sha256']
 subprocess.run(['tar','xf',key+'.xz','--strip-components=1'],check=True)
PY
bin/nvcc --version
