"""Exact original recorder timestamps and message IDs, independent of wall clock."""
from bindings import *
import numpy as np

TOPICS = {'image': '/camera/image_raw', 'cloud': '/iv_points',
          'imu': '/imu/data', 'gnss': '/gnss/nav'}


class BagIndex:
    def __init__(self, config, kinds):
        self.config = config
        self.data = {}
        self.duplicates_seen = {}
        with np.load(config['timestamp_index'], allow_pickle=False) as data:
            for kind in kinds:
                prefix = TOPICS[kind].strip('/').replace('/', '_')
                fields = {k: data[prefix + '_' + k] for k in ['header', 'recorder', 'id', 'file']}
                order = np.argsort(fields['header'], kind='stable')
                self.data[kind] = {k: a[order] for k, a in fields.items()}

    def source(self, kind, message):
        t = stamp(message)
        a = self.data[kind]
        left = int(np.searchsorted(a['header'], t, side='left'))
        right = int(np.searchsorted(a['header'], t, side='right'))
        if left == right:
            raise ValueError('Message outside original bag index: ' + str((kind, t)))
        selected = left
        if right - left > 1:
            key = (kind, t)
            occurrence = self.duplicates_seen.get(key, 0)
            if occurrence >= right - left:
                raise ValueError('Original duplicate-stamp occurrences exhausted')
            selected += occurrence
            self.duplicates_seen[key] = occurrence + 1
        return dict(kind=kind, topic=TOPICS[kind], stamp_ns=t,
                    record_ns=int(a['recorder'][selected]),
                    file='rosbag2_' + str(int(a['file'][selected])) + '.db3',
                    message_id=int(a['id'][selected]),
                    bag_message_id=int(a['id'][selected]),
                    bag=self.config['bag'], source='original_rosbag_message',
                    frame_id=message.header.frame_id)
