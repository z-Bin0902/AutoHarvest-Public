"""Original ROS algorithms consuming only the isolated original-bag player."""
from bindings import *
from bag_index import BagIndex
import argparse
import signal
import threading
from rclpy.signals import SignalHandlerOptions
import rclpy
from rclpy.utilities import remove_ros_args
from rclpy.executors import SingleThreadedExecutor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', choices=['seg', 'nav', 'map','view'], required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    cfg = read(args.config)
    out = Path(args.output)
    assert cfg['source_mode'] == 'original_bag_replay'
    if args.role == 'nav' and cfg.get('navigation_backend', 'python') == 'cpp':
        from navigation_cpp import run
        run(cfg, out)
        return
    # Drain background publishers BEFORE invalidating their ROS context.
    stopped=threading.Event()
    signal.signal(signal.SIGINT,lambda *_:stopped.set())
    signal.signal(signal.SIGTERM,lambda *_:stopped.set())
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    if args.role == 'seg':
        from segmentation_v3 import AdaptedNode
        node = AdaptedNode(out, cfg)
    elif args.role == 'nav':
        from navigation_node import NavigationProvider
        index = BagIndex(cfg, ['imu', 'gnss'])

        class ReplayNavigation(NavigationProvider):
            def receive(self, kind, message):
                self.sources[(kind, stamp(message))] = index.source(kind, message)
                while len(self.sources) > 4096:
                    self.sources.popitem(last=False)
                super().receive(kind, message)

        node = ReplayNavigation(out, cfg)
    elif args.role=='view':
        from viewer_node import Viewer
        node=Viewer(out,cfg)
    else:
        from native_node import LiveMap
        index = BagIndex(cfg, ['image', 'cloud'])

        class ReplayMap(LiveMap):
            def receive(self, kind, message):
                self.sources[(kind, stamp(message))] = index.source(kind, message)
                while len(self.sources) > 256:
                    self.sources.pop(next(iter(self.sources)))
                super().receive(kind, message)

        node = ReplayMap(out, cfg)
    write(out/(args.role + '_ready.json'), dict(ready=True, source_mode=cfg['source_mode']))
    executor=SingleThreadedExecutor();executor.add_node(node)
    profiler=None
    if args.role=='nav' and os.environ.get('AUTOHAR_PROFILE_NAVIGATION_CALLBACKS')=='1':
        import cProfile
        profiler=cProfile.Profile();profiler.enable()
    try:
        while rclpy.ok() and not node.failure and not stopped.is_set():
            executor.spin_once(timeout_sec=None if args.role=='nav' else .05)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if profiler is not None:
            profiler.disable();profiler.dump_stats(str(out/'navigation_callbacks.prof'))
        executor.remove_node(node);executor.shutdown()
        node.close()
        if args.role == 'seg':
            node.save()
        node.destroy_node()
        rclpy.try_shutdown()
    if node.failure:
        raise RuntimeError(node.failure)


if __name__ == '__main__':
    main()
