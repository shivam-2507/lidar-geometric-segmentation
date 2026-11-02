"""Install and boot-check the Waymo kernel from the default Colab kernel."""

def install_waymo_kernel():
    import sys
    from pathlib import Path
    if Path(sys.prefix) == Path('/content/waymo-py310'):
        print('Already using the Waymo kernel. Continue at section 2; to rebuild, select the default Colab kernel first.')
    else:
        # Run this ONCE per new Colab server using its default Python 3 kernel.
        # Do not select a local Mac interpreter: Waymo's wheel is Linux-only.
        import sys, subprocess, platform, os, json
        from pathlib import Path
        assert sys.platform == 'linux' and platform.machine() == 'x86_64', 'Use the remote Colab server.'
        def run(args):
            print('Running:', ' '.join(str(a) for a in args), flush=True)
            result = subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            print(result.stdout, flush=True)
            result.check_returncode()
        run([sys.executable, '-m', 'pip', 'install', '-q', 'uv'])
        VENV = Path('/content/waymo-py310')
        PY310 = str(VENV/'bin/python')
        run([sys.executable, '-m', 'uv', 'venv', str(VENV), '--python', '3.10', '--seed', '--allow-existing'])
        req = Path(__file__).with_name('requirements.txt')
        run([sys.executable, '-m', 'uv', 'pip', 'install', '--python', PY310, '-r', str(req)])
        run([PY310, '-m', 'pip', 'check'])
        run([PY310, '-c', "import sys,tensorflow as tf; from waymo_open_dataset import v2; from waymo_open_dataset.v2.perception.utils import lidar_utils; import open3d,google.cloud.storage; print(sys.version); print('TensorFlow',tf.__version__); print('Waymo v2 conversion imports OK')"])
        run([PY310, '-m', 'ipykernel', 'install', '--user', '--name', 'waymo-py310', '--display-name', 'Python 3.10 (Waymo SDK)'])
        # Authenticate after installing the SDK, before starting the data workflow.
        from google.colab import drive, auth
        drive.mount('/content/drive')
        auth.authenticate_user()
        # Carry only the ADC filename, if Colab sets it. Never copy tokens into the notebook.
        from jupyter_client.kernelspec import KernelSpecManager
        spec_path = Path(KernelSpecManager().get_kernel_spec('waymo-py310').resource_dir)/'kernel.json'
        spec = json.loads(spec_path.read_text())
        # Override Colab's global kernel class, which is unavailable inside this venv.
        spec['argv'].extend(['--IPKernelApp.kernel_class=ipykernel.ipkernel.IPythonKernel', '--IPKernelApp.extensions=[]', '--IPKernelApp.extra_extensions=[]'])
        if os.environ.get('GOOGLE_APPLICATION_CREDENTIALS'):
            spec.setdefault('env', {})['GOOGLE_APPLICATION_CREDENTIALS'] = os.environ['GOOGLE_APPLICATION_CREDENTIALS']
        spec_path.write_text(json.dumps(spec, indent=2))

        # Verify the registered kernel can boot, not only import packages.
        from jupyter_client import KernelManager
        log = open('/content/waymo-kernel-startup.log', 'w+')
        km = KernelManager(kernel_name='waymo-py310')
        try:
            km.start_kernel(stdout=log, stderr=log)
            kc = km.client()
            kc.start_channels()
            kc.wait_for_ready(timeout=30)
            print('REGISTERED KERNEL BOOT OK')
        finally:
            km.shutdown_kernel(now=True)
            log.seek(0)
            print(log.read())
            log.close()
        print('READY: Select Kernel -> Select Another Kernel -> Colab -> existing server -> Python 3.10 (Waymo SDK).')
        print('Refresh the kernel list if needed. Stay in this notebook and continue at section 2 after switching.')
