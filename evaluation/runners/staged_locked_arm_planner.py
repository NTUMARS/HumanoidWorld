"""Legacy file-exchange adapter to the registered selected-arm path solver.

Uses production model validation and planning unchanged. The caller supplies
current measured locks and native support geometry. Full native sweeps remain
the caller's admission gate; this worker does not qualify a grasp.
"""
import argparse
import json
from pathlib import Path
import time

from humanoid_newton.planning.curobo_arm_worker import solve


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exchange',type=Path,required=True)
    args=parser.parse_args();exchange=args.exchange
    (exchange/'ready').write_text('registered_selected_arm')
    index=0
    while True:
        path=exchange/f'request-{index:03}.json'
        while not path.exists():time.sleep(.05)
        request=json.loads(path.read_text())
        if request.get('stop'):return
        try:
            response=solve(request['native_request'],request['registered_config'])
        except Exception as error:
            response=dict(success=False,status=repr(error))
        temporary=exchange/f'response-{index:03}.tmp'
        temporary.write_text(json.dumps(response));temporary.replace(exchange/f'response-{index:03}.json')
        print(json.dumps({k:v for k,v in response.items() if k not in ('positions','locked_q')}),flush=True)
        index+=1


if __name__=='__main__':main()
