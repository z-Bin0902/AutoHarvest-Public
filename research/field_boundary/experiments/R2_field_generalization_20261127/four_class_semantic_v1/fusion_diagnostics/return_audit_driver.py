"""Extract the acquisition config and device-returned startup command from each source session."""
import hashlib
import json
import re
import sqlite3
from pathlib import Path


HERE = Path(__file__).resolve().parent
SESSIONS = json.loads((HERE / "return_audit.json").read_text())["by_recording"]
ROOTS = [Path(p) for p in ("/media/router/recording2/Lidar_Camera_Data",
                           "/media/router/Store/Lidar_Camera_Data", "/data/Lidar_Camera_Data")]
PATTERNS = {
    "driver_multiple_return": r"^\s*multiple_return:\s*(\d+)",
    "request_set_return_mode": r"Requesting /command/\?set_return_mode=(\d+)",
    "device_startup_multireturn": r"remote command_line:.*?--multireturn[ =](\d+)",
    "device_startup_reflectance": r"remote command_line:.*?--reflectance[ =](\d+)",
    "driver_reflectance_mode": r"^\s*reflectance_mode:\s*(\d+)",
    "request_reflectance_mode": r"Requesting /command/\?set_reflectance_mode=(\d+)",
    "sdk": r"LIDAR SDK version is ([^\s]+)",
    "firmware": r"Firmware Version:\s*(\S+)",
    "packet_mode": r"^\s*packet_mode:\s*(\d+)",
    "failed_return_setting": r"(set_return_mode failed)",
    "actual_packet_type_if_logged": r"(?:packet_type|pointcloud_type|pkt_type):?\s+(INNO_\w+)"
}
recordings = []
for session in SESSIONS:
    p = next(r/session for r in ROOTS if (r/session/"logs/lidar.log").is_file())
    logfile = p/"logs/lidar.log"
    matches = {k:[] for k in PATTERNS}
    digest=hashlib.sha256()
    with logfile.open("rb") as stream:
        for i,raw in enumerate(stream,1):
            digest.update(raw)
            text=raw.decode("utf-8",errors="replace")
            for field,pattern in PATTERNS.items():
                m=re.search(pattern,text)
                if m:
                    item=dict(line=i,value=m[1])
                    if field=="device_startup_multireturn":
                        cmd_fields=re.search(r"--reflectance\s+\d+\s+--multireturn\s+\d+",text)
                        if cmd_fields: item["device_reported_arguments"]=cmd_fields[0]
                    if field in ("driver_multiple_return","request_set_return_mode","packet_mode","firmware"):
                        item["evidence"]=m[0].strip()
                    matches[field].append(item)
    # Inspect source topic inventories, including volumes whose recording was interrupted.
    # Never materialize messages or write to the recorded databases.
    topic_names=set(); shard_errors=[]; shards=sorted((p/"rosbag2").glob("*.db3"))
    for shard in shards:
        try:
            db=sqlite3.connect(shard.as_uri()+"?mode=ro&immutable=1",uri=True)
            try: topic_names.update(r[0] for r in db.execute("select name from topics"))
            finally: db.close()
        except sqlite3.Error as e:
            shard_errors.append({"path":str(shard),"error":str(e)})
    recordings.append(dict(session=session,frozen_frames=SESSIONS[session]["frames"],lidar_log=str(logfile),
                           log_sha256=digest.hexdigest(), evidence=matches, rosbag_total_shards=len(shards),
                           rosbag_topic_inventory_errors=shard_errors,
                           has_iv_points="/iv_points" in topic_names,
                           recorded_packet_topics=[t for t in sorted(topic_names) if "packet" in t.lower()]))
result=dict(records=recordings, frozen_sessions=len(recordings),frozen_frames=sum(r["frozen_frames"] for r in recordings),
            scope="Read the acquisition-time driver config, the mode request and the device-reported command line. No live sensor queries.",
            sources_relative_to_workspace={
                "return_mode_enum":"ws_lidar_driver/seyond_ros_driver/src/seyond_lidar_ros/src/seyond_sdk/src/sdk_common/inno_lidar_packet.h:237",
                "compact_RWG_return_bit":"ws_lidar_driver/seyond_ros_driver/src/seyond_lidar_ros/src/seyond_sdk/src/sdk_common/inno_lidar_packet.h:663",
                "SDK_multi_return_slot_assignment":"ws_lidar_driver/seyond_ros_driver/src/seyond_lidar_ros/src/seyond_sdk/src/sdk_common/inno_lidar_packet_utils.cpp:451",
                "ros_flags_and_return_mapping":"ws_lidar_driver/seyond_ros_driver/src/seyond_lidar_ros/src/driver/driver_lidar.cc:569",
                "reading_reflectance_or_intensity":"ws_lidar_driver/seyond_ros_driver/src/seyond_lidar_ros/src/driver/driver_lidar.cc:551",
                "original_point_fields_to_numpy":"field_boundary_fusion_R2_20261127/tools/recordings.py:73",
                "raw_visible_points":"field_boundary_fusion_R2_20261127/tools/fusion.py:90",
                "current_raster_creation":"AutoHar_Papers/01_田间边界识别/experiments/R2_field_generalization_20261127/four_class_semantic_v1/training80/semantic_data.py:19",
                "four_channels_for_both_arms":"AutoHar_Papers/01_田间边界识别/experiments/R2_field_generalization_20261127/four_class_semantic_v1/encoder_middle_fusion80/input_data.py:25"})
path=HERE/"return_audit_driver.json"; stage=path.with_suffix(".tmp")
stage.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n"); stage.replace(path)
for r in recordings:
    print(r["session"],{k:[x["value"] for x in r["evidence"][k]] for k in ("driver_multiple_return","request_set_return_mode","device_startup_multireturn","firmware")})
