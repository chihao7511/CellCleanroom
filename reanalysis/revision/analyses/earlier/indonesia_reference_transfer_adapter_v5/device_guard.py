"""Qualification-only host-pinned null device in an isolated mount namespace."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import stat
import sys

HERE = Path(__file__).resolve().parent
FIELDS = ('mode','uid','gid','dev','ino','rdev','nlink')
NAMESPACES = ('mnt','net','pid','user')
INODE_FIELDS = ('mode','dev','ino','rdev','nlink')


def need(ok, message):
    if not ok:
        raise ValueError(message)


def identity(value):
    return {name:getattr(value,'st_'+name) for name in FIELDS}


def snapshot():
    return dict(directory=identity(os.lstat('/dev')), null=identity(os.lstat('/dev/null')),
                namespaces={name:os.readlink('/proc/self/ns/'+name) for name in NAMESPACES},
                euid=os.geteuid(),egid=os.getegid(),
                uid_map=[[int(v) for v in line.split()] for line in Path('/proc/self/uid_map').read_text().splitlines()],
                gid_map=[[int(v) for v in line.split()] for line in Path('/proc/self/gid_map').read_text().splitlines()])


def validate_shape(value):
    need(type(value) is dict and set(value) == {'directory','null','namespaces','euid','egid','uid_map','gid_map'},
         'Exact device snapshot')
    for key in ('euid','egid'):
        need(type(value[key]) is int and value[key] > 0, 'Non-root pinned execution identity')
    for key in ('uid_map','gid_map'):
        need(type(value[key]) is list and bool(value[key]) and all(type(row) is list and len(row) == 3 and
             all(type(v) is int and v >= 0 for v in row) and row[2] > 0 for row in value[key]), 'Typed namespace map')
    for key in ('directory','null'):
        item = value[key]
        need(type(item) is dict and set(item) == set(FIELDS) and
             all(type(item[f]) is int and item[f] >= 0 for f in FIELDS), 'Typed complete stat identity')
    spaces = value['namespaces']
    need(type(spaces) is dict and set(spaces) == set(NAMESPACES), 'Exact namespace set')
    for name in NAMESPACES:
        text = spaces[name]
        need(type(text) is str and text.startswith(name+':[') and text.endswith(']') and
             text[len(name)+2:-1].isdigit(), 'Kernel namespace identity')


def directory_ok(value, owners):
    return stat.S_ISDIR(value['mode']) and value['uid'] in owners and not value['mode'] & 0o022


def validate_host(host):
    validate_shape(host)
    need(directory_ok(host['directory'], {0}), 'Trusted host /dev parent')
    null = host['null']
    need(stat.S_ISCHR(null['mode']) and null['uid'] == 0 and null['nlink'] == 1 and
         stat.S_IMODE(null['mode']) == 0o666 and
         (os.major(null['rdev']),os.minor(null['rdev'])) == (1,3), 'Trusted host null device')


def validate_child(host, child, euid):
    validate_host(host); validate_shape(child)
    need(type(euid) is int and euid >= 0, 'Exact child effective UID')
    need(euid == child['euid'] == host['euid'] and child['egid'] == host['egid'], 'Same execution user/group')
    need(directory_ok(child['directory'], {euid}) and child['directory']['gid'] == child['egid'],
         'Secure private child /dev directory')
    need(all(child['null'][key] == host['null'][key] for key in INODE_FIELDS),
         'Read-only bind must preserve exact host kernel inode identity')
    need(all(child['namespaces'][name] != host['namespaces'][name] for name in NAMESPACES),
         'Fresh mount, network, PID and user namespaces')
    # Pinned non-setuid bwrap uses nested single-ID user namespaces. Root-owned
    # host inodes remain the same objects, with unmapped owner IDs shown as 65534.
    need(child['uid_map'] == [[euid,0,1]] and child['gid_map'] == [[child['egid'],0,1]],
         'Exact observed bwrap single-ID maps')
    need(child['null']['uid'] == child['null']['gid'] == 65534, 'Exact unmapped device owner projection')


def validate_evidence(evidence, imported, command, command_sha):
    validate_child(evidence['host'],evidence['child'],evidence['child_euid'])
    need(evidence['host'] == command['host_device_identity'], 'Actual parent device binding')
    need(evidence['command_sha256'] == command_sha and
         evidence['go'] == imported['go'] == command['go'], 'Same device observation command and GO')
    need(imported['child'] == evidence['child'], 'Stable device through import')
    need(type(imported['verified_opens']) is list, 'Recorded verified device opens')
    for opened in imported['verified_opens']:
        need(opened['identity'] == evidence['child']['null'] and
             opened['namespace'] == evidence['child']['namespaces'] and
             type(opened['flags']) is int and opened['flags'] == os.O_RDWR|os.O_NOFOLLOW|os.O_CLOEXEC,
             'Full descriptor and namespace identity per open')


def guard_class():
    # Inherit the sealed denial/optional-uname policy, not a weaker replacement.
    folder = HERE.parent/'public_reference_indonesia_capacity_audit_v3'
    bindings = json.loads((HERE/'BINDINGS.json').read_text())['dependencies']
    for name in ('import_guard','import_guard_strict'):
        path = folder/(name+'.py')
        need(hashlib.sha256(path.read_bytes()).hexdigest() == bindings[str(path.relative_to(HERE.parent))],
             'Sealed import guard source changed')
        if name in sys.modules:
            need(Path(sys.modules[name].__file__).resolve() == path, 'Unexpected preloaded guard')
    sys.path.insert(0,str(folder))
    try:
        base = importlib.import_module('import_guard').ImportGuard
    finally:
        sys.path.pop(0)

    class DeviceGuard(base):
        def __init__(self, output, host):
            super().__init__(output)
            self.host_device = host
            self.child_device = snapshot()
            self.device_euid = os.geteuid()
            validate_child(host,self.child_device,self.device_euid)

        def verify_identity(self):
            observed = snapshot()
            if observed != self.child_device:
                self.reject('device_identity',(observed,), 'Child device or namespace identity changed')
            return observed

        def safe_open(self, path, flags, mode=0o777, *, dir_fd=None):
            if self.phase != 'import' or path != '/dev/null' or dir_fd is not None:
                return self.raw_open(path,flags,mode,dir_fd=dir_fd)
            if type(flags) is not int or flags & ~(os.O_CLOEXEC | os.O_NOFOLLOW) != os.O_RDWR:
                self.reject('open',(path,None,flags), 'Unexpected /dev/null open flags')
            self.verify_identity()
            self.null_open_pending = True
            try:
                fd = self.raw_open('/dev/null',self.null_flags)
            finally:
                self.null_open_pending = False
            try:
                descriptor = identity(os.fstat(fd))
                if descriptor != self.child_device['null']:
                    self.reject('open',(path,None,flags), '/dev/null descriptor identity changed')
                self.verify_identity()
            except BaseException:
                os.close(fd)
                raise
            self.null_devices.append(dict(identity=descriptor, flags=self.null_flags,
                                          namespace=self.child_device['namespaces']))
            return fd

    return DeviceGuard
