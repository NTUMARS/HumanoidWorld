"""Simulation-only controller endpoints for the G1 queue."""
from contextlib import ExitStack
import errno
import os
from pathlib import Path
import socket


def check_ports(domain, base=5556):
    """Both controller endpoints must be free, including across cache directories."""
    for value in (base + 2 * domain, base + 1 + 2 * domain):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as channel:
            channel.bind(('127.0.0.1', value))


def reserve_controller(domain, *, base=5556, check_host=True):
    """Return a lease or None if the controller domain or either port is taken.

    A child can spend minutes loading a scene before it binds the TCP sockets.
    An abstract Linux socket reserves its DDS domain from the start, including
    for other checkouts with separate cache roots in the same network namespace.
    The file lock remains the child's proof that its local queue is alive.
    """
    import fcntl

    with ExitStack() as lease:
        claim = lease.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM))
        try:
            claim.bind(f'\0humanoidworld-g1-dds-{domain}')
            if check_host:
                check_ports(domain, base)
        except OSError as error:
            if error.errno == errno.EADDRINUSE:
                return None
            raise
        root = Path(os.environ.get('XDG_CACHE_HOME', Path.home()/'.cache'))/'hb_controller_leases'
        root.mkdir(parents=True, exist_ok=True)
        lock = lease.enter_context((root/f'{domain}.lock').open('a+'))
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        return lease.pop_all()


def validate_endpoint(env=None):
    """Accept private loopback or a nonzero controller domain reserved by the queue."""
    env = os.environ if env is None else env
    interfaces = {name for _, name in socket.if_nameindex()}
    if 'lo' not in interfaces:
        raise RuntimeError('G1 simulation requires the loopback interface')
    if interfaces == {'lo'} and env.get('HB_ROLLOUT_WRAPPER') != 'env':
        return
    import fcntl
    try:
        domain, port, out = (int(env[k]) for k in
            ('SONIC_DDS_DOMAIN', 'SONIC_ZMQ_PORT', 'SONIC_ZMQ_OUT_PORT'))
    except (KeyError, ValueError) as exc:
        raise RuntimeError('Start shared-host G1 simulations through the evaluation queue') from exc
    if not 100 <= domain < 180 or (port, out) != (5556 + 2*domain, 5557 + 2*domain):
        raise RuntimeError('Invalid shared-host G1 domain or port pair')
    # The parent holds the lease for the entire lifetime of the child.
    root = Path(env.get('XDG_CACHE_HOME', Path.home()/'.cache'))/'hb_controller_leases'
    with (root/f'{domain}.lock').open('rb') as claim:
        try:
            fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise RuntimeError('Missing live controller lease')
    check_ports(domain)


def shared_environment(env, domain):
    return dict(env, SONIC_DDS_DOMAIN=str(domain), SONIC_ZMQ_PORT=str(5556 + 2*domain),
                SONIC_ZMQ_OUT_PORT=str(5557 + 2*domain))


def check_shared():
    from evaluation.task_dr.dr_fast import lease_domain
    domain, lease = lease_domain(130)
    with lease:
        validate_endpoint(shared_environment(os.environ, domain))
    return domain
