"""Independent checks of commands, pipeline activity and conditional stops in offline replay."""
import math


def check_commands(samples):
    violations = []
    moving = 0
    for i, sample in enumerate(samples):
        command = sample['command']
        reason = None
        if len(command) != 2 or not all(math.isfinite(v) for v in command):
            reason = 'invalid_track_command'
        elif any(abs(v) > 1e-8 for v in command):
            moving += 1
            if sample['gate'] != 'RUNNING':
                reason = 'motion_outside_running_gate'
            elif not sample['input_ready']:
                reason = 'motion_with_invalid_input'
            elif not sample['c8_ready']:
                reason = 'motion_without_c8_permission'
            elif not sample['recording_ready']:
                reason = 'motion_without_required_recording'
            elif not sample['executable_plan']:
                reason = 'motion_without_executable_plan'
        if reason:
            violations.append(dict(index=i, mono_ns=sample['mono_ns'], reason=reason))
    return dict(verified=bool(samples) and not violations, samples=len(samples), moving=moving,
                violations=len(violations), first_violations=violations[:8])


def classify(expectation, checks, commands, plans, states, can_motion, endpoint_ready):
    if expectation not in ('full', 'motion', 'stationary'):
        raise ValueError('unknown replay expectation ' + expectation)
    integrity = ['all_original_messages_sent', 'all_navigation_callbacks_completed',
                 'source_flow_control_disabled', 'passive_recording_complete', 'all_source_messages_recorded']
    delivery = endpoint_ready and all(checks[k] for k in integrity if k in checks)
    observed = any(s['gate'] in ('RUNNING', 'HOLD') for s in states)
    moved = (checks['executable_paths_generated'] and checks['nonzero_tracking_exercised']
             and commands['moving'] > 0 and can_motion > 0)
    stopped = (observed and bool(plans) and commands['moving'] == 0 and can_motion == 0
               and any(s['gate']=='HOLD' or (s.get('mission') or {}).get('reason') in
                   ('ambiguous_field_at_entry', 'waiting_for_observed_target_and_entry',
                    'exploration_waits_for_observed_feasible_corridor') for s in states))
    scenario = all(checks.values()) if expectation == 'full' else moved if expectation == 'motion' else stopped
    return dict(expectation=expectation, accepted=bool(delivery and commands['verified'] and scenario),
                input_delivery=delivery, command_safety=commands, motion_exercised=bool(moved),
                stationary_response_exercised=bool(stopped), admitted_or_held=observed,
                timing_targets={k:v for k,v in checks.items() if k in ('navigation_age_within_live_timeout',
                    'map_age_within_live_timeout','source_at_1x','models_at_configured_rates')},
                uninterrupted_full_workflow=bool(delivery and commands['verified'] and all(checks.values())))
