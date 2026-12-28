"""Read command records from archived and current experiment logs."""

import shlex


def parse_command(line):
    """Return the NDR subcommand and its flags from a recorded invocation."""
    tokens = shlex.split(line)
    if tokens[:1] == ["Command"]:
        tokens = tokens[2:]
    if tokens[:1] == ["-u"]:
        tokens = tokens[1:]
    legacy = {"training/train_xdg.py": "train", "training/train_voxelfem.py": "voxel"}
    if tokens and tokens[0] in legacy:
        entry, flags = legacy[tokens[0]], tokens[1:]
    elif tokens[:2] == ["-m", "ndr"] and len(tokens) >= 3:
        entry, flags = tokens[2], tokens[3:]
    else:
        return None, {}
    return entry, dict(zip(flags[::2], flags[1::2]))
