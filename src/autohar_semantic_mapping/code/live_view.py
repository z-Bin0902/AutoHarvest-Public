"""RViz view for this run's real segmentation and accumulated semantic map."""
from pathlib import Path
import yaml


def write_view(path, frame):
    def topic(name):
        return {'Value': name, 'Depth': 2, 'History Policy': 'Keep Last',
                'Reliability Policy': 'Best Effort', 'Durability Policy': 'Volatile'}

    displays = [
        {'Class': 'rviz_default_plugins/Grid', 'Name': 'Metric grid', 'Enabled': True,
         'Cell Size': 5, 'Plane Cell Count': 40, 'Alpha': 0.3,
         'Reference Frame': '<Fixed Frame>'},
        {'Class': 'rviz_default_plugins/PointCloud2', 'Name': 'Accumulated semantic map',
         'Enabled': True, 'Topic': topic('/semantic_mapping/map'),
         'Position Transformer': 'XYZ', 'Color Transformer': 'RGB8',
         'Style': 'Flat Squares', 'Size (m)': 0.25, 'Size (Pixels)': 3,
         'Alpha': 1, 'Decay Time': 0, 'Use Fixed Frame': True},
        {'Class': 'rviz_default_plugins/PointCloud2', 'Name': 'Latest RGB observations (optional)',
         'Enabled': False, 'Topic': topic('/semantic_mapping/observations'),
         'Position Transformer': 'XYZ', 'Color Transformer': 'RGB8',
         'Style': 'Points', 'Size (Pixels)': 3, 'Decay Time': 0},
        {'Class': 'rviz_default_plugins/Image', 'Name': 'New SegFormer overlay',
         'Enabled': True, 'Topic': topic('/segformer/overlay'),
         'Transport Hint': 'raw', 'Normalize Range': True},
        {'Class': 'rviz_default_plugins/Image', 'Name': 'Camera image',
         'Enabled': True, 'Topic': topic('/camera/image_raw'), 'Transport Hint': 'raw'},
    ]
    config = {
        'Panels': [{'Class': 'rviz_common/Displays', 'Name': 'Displays'},
                   {'Class': 'rviz_common/Views', 'Name': 'Views'}],
        'Visualization Manager': {
            'Class': '', 'Name': 'root', 'Enabled': True, 'Displays': displays,
            'Global Options': {'Fixed Frame': frame, 'Background Color': '32; 36; 42',
                               'Frame Rate': 10},
            'Tools': [{'Class': 'rviz_default_plugins/MoveCamera'},
                      {'Class': 'rviz_default_plugins/Select'},
                      {'Class': 'rviz_default_plugins/FocusCamera'}],
            'Views': {'Current': {'Class': 'rviz_default_plugins/Orbit', 'Distance': 80,
                                 'Focal Point': {'X': 0, 'Y': 0, 'Z': 0}, 'Pitch': 1.25,
                                 'Yaw': 0, 'Target Frame': '<Fixed Frame>'}},
            'Transformation': {'Current': {'Class': 'rviz_default_plugins/TF'}}},
        'Window Geometry': {'Width': 1500, 'Height': 950, 'X': 20, 'Y': 20}}
    Path(path).write_text(yaml.safe_dump(config, sort_keys=False))
    return Path(path)
