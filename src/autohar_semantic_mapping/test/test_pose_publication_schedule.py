"""Exercise the production publication scheduler with a deterministic monotonic clock."""
from pathlib import Path
import subprocess


def test_frontier_and_heartbeat_deadlines(tmp_path):
    source = tmp_path / 'pose_schedule.cpp'
    source.write_text(r'''#include "pose_publication_schedule.hpp"
#include <cassert>
using autohar_nav::PosePublicationSchedule;

int main() {
    PosePublicationSchedule schedule;
    constexpr long long ms = 1'000'000;
    assert(schedule.due(0, -1));
    schedule.sent(0, -1);
    assert(schedule.due(ms, 10));
    schedule.sent(ms, 10);
    assert(!schedule.due(50 * ms, 11));
    assert(schedule.due(51 * ms, 12));
    schedule.sent(51 * ms, 12);
    assert(!schedule.due(150 * ms, 12));
    assert(schedule.due(151 * ms, 12));
    schedule.sent(151 * ms, 12);
    // A heartbeat carrying the old pose must not mask a new batch.
    assert(schedule.due(152 * ms, 13));
    schedule.sent(152 * ms, 13);
    assert(!schedule.due(153 * ms, 14));
    // Under continuous advancement, expensive messages remain bounded.
    unsigned updates = 0;
    for (int t = 153; t <= 1152; ++t) {
        if (schedule.due(t * ms, t)) {
            schedule.sent(t * ms, t);
            ++updates;
        }
    }
    assert(updates == 20);
    // A stationary/error heartbeat still reaches quality consumers.
    assert(!schedule.due(1251 * ms, 1152));
    assert(schedule.due(1252 * ms, 1152));
}
''')
    headers = Path(__file__).resolve().parents[1] / 'code'
    target = tmp_path / 'pose_schedule'
    subprocess.run(['c++', '-std=c++17', '-I', str(headers), str(source), '-o', str(target)], check=True)
    subprocess.run([str(target)], check=True)
