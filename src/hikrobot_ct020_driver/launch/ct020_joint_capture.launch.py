# -*- coding: utf-8 -*-
"""Fail-closed entry point for the validated joint-capture supervisor.

This launch never starts sensor processes directly.  It delegates the complete
preflight -> drivers -> guard -> recorder -> safe stop -> validator lifecycle
to scripts/sync_capture/sync_capture.sh.
"""

import os
import re
from pathlib import Path

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    ExecuteProcess,
    LogInfo,
    OpaqueFunction,
    SetEnvironmentVariable,
)
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration


WORKSPACE_ROOT = '/home/router/Data/ws_AutoHar_v2.0'
SUPERVISOR_SCRIPT = os.path.join(
    WORKSPACE_ROOT, 'scripts', 'sync_capture', 'sync_capture.sh')
DEFAULT_CAPTURE_ROOT = 'auto'
DEFAULT_SESSION_LABEL = 'capture'
DEFAULT_DURATION_S = '0'
DEFAULT_DEFER_VALIDATION = 'false'
# Humble normalizes these through the substitution API, which requires text.
SIGTERM_TIMEOUT_S = '3600'
SIGKILL_TIMEOUT_S = '60'


def _parse_bool(value, name):
    normalized = str(value).strip().lower()
    if normalized in ('1', 'true', 'yes', 'on'):
        return True
    if normalized in ('0', 'false', 'no', 'off'):
        return False
    raise ValueError('%s must be true or false' % name)


def _validate_session_label(value):
    label = str(value)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}', label):
        raise ValueError(
            'session_label must use A-Z/a-z/0-9/._- and be <=64 chars')
    return label


def _validate_duration(value):
    text = str(value)
    if not re.fullmatch(r'[0-9]+', text):
        raise ValueError('duration must be a non-negative integer')
    if len(text) > 7:
        raise ValueError('duration is unreasonably large')
    duration = int(text, 10)
    if 0 < duration < 10:
        raise ValueError('duration must be 0 (manual stop) or at least 10s')
    return str(duration)


def _contains_control_character(value):
    return any(ord(character) < 32 or ord(character) == 127
               for character in value)


def _is_within(path, parent):
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _validate_capture_root(value):
    raw = str(value)
    if raw == 'auto':
        return raw
    if not raw:
        raise ValueError('capture_root must not be empty')
    if _contains_control_character(raw):
        raise ValueError('capture_root must not contain control characters')
    raw_candidate = Path(raw)
    if not raw_candidate.is_absolute():
        raise ValueError('capture_root must be an absolute path')
    lexical_candidate = Path(os.path.abspath(raw))
    candidate = lexical_candidate.resolve(strict=False)

    protected_system_roots = tuple(Path(path) for path in (
        '/', '/bin', '/boot', '/dev', '/etc', '/lib', '/lib64', '/proc',
        '/run', '/sbin', '/sys', '/usr', '/var'))
    for protected in protected_system_roots:
        if candidate == protected or (
                protected != Path('/') and _is_within(candidate, protected)):
            raise ValueError(
                'capture_root is a protected system path: %s' % candidate)

    workspace = Path(WORKSPACE_ROOT).resolve(strict=False)
    workspace_data = workspace / 'data'
    if candidate == workspace:
        raise ValueError('capture_root must not be the workspace root')
    if _is_within(candidate, workspace) and not (
            candidate == workspace_data or
            _is_within(candidate, workspace_data)):
        raise ValueError(
            'inside the workspace, capture_root must be under %s' %
            workspace_data)
    if candidate != lexical_candidate:
        raise ValueError(
            'capture_root must not traverse symbolic links: %s' % raw)
    if not candidate.is_dir():
        raise ValueError(
            'capture_root must already exist as a directory: %s' % candidate)
    return str(candidate)


def _build_command(session_label, duration_s, capture_root, assume_yes,
                    allow_live_view_load=False, defer_validation=False):
    command = [
        '/bin/bash', SUPERVISOR_SCRIPT, 'run', session_label,
        '--duration', duration_s,
    ]
    if capture_root != 'auto':
        command.extend(['--capture-root', capture_root])
    if assume_yes:
        command.append('--yes')
    if allow_live_view_load:
        command.append('--allow-live-view-load')
    if defer_validation:
        command.append('--defer-validation')
    return command


def _on_capture_exit(event, _context):
    return_code = event.returncode
    if return_code != 0:
        raise RuntimeError(
            'sync_capture supervisor exited with code %s; inspect the '
            'session logs and INVALID/ABORTED marker' % return_code)
    return [
        LogInfo(msg=(
            'sync_capture exited cleanly; verify the final marker or run '
            'sync_capture.sh finalize for VALIDATION_PENDING')),
        EmitEvent(event=Shutdown(
            reason='joint-capture supervisor finished')),
    ]


def _setup(context, *args, **kwargs):
    session_label = _validate_session_label(
        LaunchConfiguration('session_label').perform(context))
    duration_s = _validate_duration(
        LaunchConfiguration('duration').perform(context))
    capture_root = _validate_capture_root(
        LaunchConfiguration('capture_root').perform(context))
    assume_yes = _parse_bool(
        LaunchConfiguration('assume_yes').perform(context), 'assume_yes')
    allow_live_view_load = _parse_bool(
        LaunchConfiguration('allow_live_view_load').perform(context),
        'allow_live_view_load')
    defer_validation = _parse_bool(
        LaunchConfiguration('defer_validation').perform(context),
        'defer_validation')
    if not assume_yes:
        raise RuntimeError(
            'launch stdin cannot safely carry the hardware YES prompt. '
            'Complete the six hardware checks and sudo -v, then set '
            'assume_yes:=true; use sync_capture.sh directly for an '
            'interactive confirmation')
    if not Path(SUPERVISOR_SCRIPT).is_file():
        raise RuntimeError(
            'joint-capture supervisor is missing: %s' % SUPERVISOR_SCRIPT)

    return [ExecuteProcess(
        cmd=_build_command(
            session_label, duration_s, capture_root, assume_yes,
            allow_live_view_load, defer_validation),
        cwd=WORKSPACE_ROOT,
        shell=False,
        output='screen',
        emulate_tty=True,
        respawn=False,
        sigterm_timeout=SIGTERM_TIMEOUT_S,
        sigkill_timeout=SIGKILL_TIMEOUT_S,
        on_exit=_on_capture_exit,
    )]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'session_label',
            default_value=DEFAULT_SESSION_LABEL,
            description='Safe session suffix; UTC prefix is added automatically.'),
        DeclareLaunchArgument(
            'duration',
            default_value=DEFAULT_DURATION_S,
            description=(
                'Seconds to capture. 0 has no planned deadline; Ctrl+C, the '
                'safe stop command, a guard fault or low disk can stop it. '
                'Nonzero values must be at least 10.')),
        DeclareLaunchArgument(
            'capture_root',
            default_value=DEFAULT_CAPTURE_ROOT,
            description=(
                'auto prefers the dedicated /data disk and uses the workspace '
                'default if absent/unmounted. An explicit absolute directory '
                'is strict and never falls back.')),
        DeclareLaunchArgument(
            'assume_yes',
            default_value='false',
            description=(
                'Required true only after the documented six hardware '
                'checks. This skips only the text prompt, never preflight.')),
        DeclareLaunchArgument(
            'allow_live_view_load',
            default_value='false',
            description=(
                'Keep false for viewer-off capture. Set true only for the '
                'intentional subscriber-only live-view load test.')),
        DeclareLaunchArgument(
            'defer_validation',
            default_value=DEFAULT_DEFER_VALIDATION,
            description=(
                'Keep false for synchronous final validation. Set true to '
                'return after hardware-safe stop with VALIDATION_PENDING; '
                'run sync_capture.sh finalize later while capture is idle.')),
        SetEnvironmentVariable(
            name='RMW_IMPLEMENTATION', value='rmw_fastrtps_cpp'),
        OpaqueFunction(function=_setup),
    ])
