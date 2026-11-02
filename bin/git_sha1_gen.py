"""
Generate the contents of the git_sha1.h file.
"""

import argparse
import hashlib
import os
import os.path
import subprocess
import sys


def get_git_sha1():
    """Try to get the git SHA1 with git rev-parse.

    A dirty worktree is a distinct codegen input: with the commit id alone, a
    persistent shader cache would reuse machine code compiled before an
    uncommitted compiler change.  Append a short digest of the dirty state, so
    that each distinct worktree produces a distinct cache key while an
    unchanged worktree keeps the same key across rebuilds.
    """
    git_dir = os.path.join(os.path.dirname(sys.argv[0]), '..', '.git')
    work_tree = os.path.dirname(git_dir)
    try:
        git_sha1 = subprocess.check_output([
            'git',
            '--git-dir=' + git_dir,
            '--work-tree=' + work_tree,
            'rev-parse',
            'HEAD',
        ], stderr=open(os.devnull, 'w')).decode("ascii").strip()
    except Exception:
        # don't print anything if it fails
        return ''

    try:
        dirty = subprocess.check_output([
            'git',
            '--git-dir=' + git_dir,
            '--work-tree=' + work_tree,
            'status',
            '--porcelain',
            '--untracked-files=no',
        ], stderr=open(os.devnull, 'w'))
        if dirty:
            diff = subprocess.check_output([
                'git',
                '--git-dir=' + git_dir,
                '--work-tree=' + work_tree,
                'diff',
                'HEAD',
            ], stderr=open(os.devnull, 'w'))
            digest = hashlib.sha256(dirty + b'\0' + diff).hexdigest()[:8]
            return git_sha1[:8] + '-dirty-' + digest
    except Exception:
        return git_sha1[:8] + '-dirty'
    return git_sha1[:10]


def write_if_different(contents):
    """
    Avoid touching the output file if it doesn't need modifications
    Useful to avoid triggering rebuilds when nothing has changed.
    """
    if os.path.isfile(args.output):
        with open(args.output, 'r') as file:
            if file.read() == contents:
                return
    with open(args.output, 'w') as file:
        file.write(contents)


parser = argparse.ArgumentParser()
parser.add_argument('--output', help='File to write the #define in',
                    required=True)
args = parser.parse_args()

override = os.environ.get('MESA_GIT_SHA1_OVERRIDE')
git_sha1 = override[:10] if override else get_git_sha1()
if git_sha1:
    write_if_different('#define MESA_GIT_SHA1 " (git-' + git_sha1 + ')"')
else:
    write_if_different('#define MESA_GIT_SHA1 ""')
