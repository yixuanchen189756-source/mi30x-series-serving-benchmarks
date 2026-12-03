"""Read local SGLang load snapshots and AMD SMI device counters into JSONL."""
import argparse
import ctypes
import json
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import signal
import threading
import time
from urllib import request


def number(value, bits):
    if isinstance(value, int) and 0 <= value < 2**bits-1:
        return value
    return None


def readint(path):
    try:
        return int(path.read_text())
    except (OSError, ValueError):
        return None


def hip_devices():
    hip = ctypes.CDLL(str(Path(os.environ.get('ROCM_PATH','/opt/rocm'))/'lib/libamdhip64.so'))
    count = ctypes.c_int()
    if hip.hipGetDeviceCount(ctypes.byref(count)):
        raise RuntimeError('hipGetDeviceCount failed')
    result = {}
    for index in range(count.value):
        bdf = ctypes.create_string_buffer(32)
        if hip.hipDeviceGetPCIBusId(bdf,len(bdf),index) == 0:
            result[bdf.value.decode().lower()] = index
    return result


class DeviceSampler:
    def __init__(self):
        import amdsmi
        self.api = amdsmi
        amdsmi.amdsmi_init()
        ordinal = hip_devices()
        self.devices = []
        for h in amdsmi.amdsmi_get_processor_handles():
            bdf = amdsmi.amdsmi_get_gpu_device_bdf(h).lower()
            self.devices.append((h,bdf,ordinal.get(bdf),Path('/sys/bus/pci/devices') / bdf))

    def read(self):
        rows = []
        for handle,bdf,ordinal,device in self.devices:
            row = {'hip_index':ordinal}
            try:
                m = self.api.amdsmi_get_gpu_metrics_info(handle)
                for dst,src in [('gfx_busy_pct','average_gfx_activity'),('memory_busy_pct','average_umc_activity'),
                                ('socket_power_w','current_socket_power')]:
                    row[dst] = number(m.get(src),16)
                row['vram_used_bytes'] = readint(device / 'mem_info_vram_used')
                row['vram_total_bytes'] = readint(device / 'mem_info_vram_total')
                for direction in ('read','write'):
                    val = m.get('xgmi_'+direction+'_data_acc')
                    row['xgmi_'+direction+'_acc_kb'] = [number(n,64) for n in val] if isinstance(val,list) else None
            except Exception as exc:
                row['error'] = type(exc).__name__
            rows.append(row)
        return rows


def read_port(host, port):
    try:
        url = f'http://{host}:{port}/v1/loads?include=all'
        with request.build_opener(request.ProxyHandler({})).open(url,timeout=1.5) as r:
            data=json.load(r)
        keys=('dp_rank','num_running_reqs','num_waiting_reqs','num_used_tokens','token_usage',
              'max_running_requests','max_total_num_tokens','total_prefill_uncached_tokens',
              'total_prefill_busy_us','decode_moments','gen_throughput')
        return {'loads': [{k:v[k] for k in keys if k in v} for v in data.get('loads',[])]}
    except (OSError,ValueError) as exc:
        return {'error':type(exc).__name__}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--mode',choices=['tp8_fp8','pd_fp8'],required=True)
    p.add_argument('--host',default='127.0.0.1',help='Host for the scheduler ports')
    p.add_argument('--ports',nargs='+',help='Colocated port, or prefill and decode ports, in that order')
    p.add_argument('--interval',type=float,default=3)
    p.add_argument('--samples',type=int,help='Stop after this many samples')
    a = p.parse_args()
    ports = ([int(n) for arg in a.ports for n in arg.split(',')] if a.ports else
             ([30000] if a.mode=='tp8_fp8' else [30001,30002]))
    if (a.interval<=0 or len(ports)!=(1 if a.mode=='tp8_fp8' else 2) or len(set(ports))!=len(ports)
            or any(not 0<n<=65535 for n in ports) or (a.samples is not None and a.samples<1)):
        p.error('Expected a positive interval, a positive sample count, and valid distinct role ports')
    stopped = threading.Event()
    for signum in (signal.SIGINT,signal.SIGTERM):
        signal.signal(signum,lambda *_: stopped.set())
    gpu_error = None
    try:
        gpu = DeviceSampler()
    except Exception as exc:
        gpu = None
        gpu_error = type(exc).__name__
    a.run_dir.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=len(ports)+1) as pool, (a.run_dir/'gpu-runtime.jsonl').open('x',buffering=1) as f:
        i = 0
        while not stopped.is_set() and (a.samples is None or i < a.samples):
            begin = time.monotonic()
            timestamp = time.time()
            work = {port:pool.submit(read_port,a.host,port) for port in ports}
            devices = pool.submit(gpu.read) if gpu is not None else None
            row = {'time_unix':timestamp,'monotonic_s':begin,
                   'ports':{port:job.result() for port,job in work.items()},
                   'gpus':devices.result() if devices else [],'gpu_error':gpu_error,
                   'elapsed_s':time.monotonic()-begin}
            f.write(json.dumps(row,separators=(',',':'))+'\n')
            i += 1
            if a.samples is None or i < a.samples:
                stopped.wait(max(0,a.interval-(time.monotonic()-begin)))
    if gpu:
        gpu.api.amdsmi_shut_down()


if __name__ == '__main__':
    main()
