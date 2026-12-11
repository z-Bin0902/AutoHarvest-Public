"""Evaluate six fixed RGB checkpoints on the frozen independent southern reference."""
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
from common import BASE, OUT, SEEDS, load, write, digest

sys.path.insert(0, str(BASE/'code'))
import run_experiment as fit
from metrics import DISK, resize, metric_selfcheck

REVIEW = OUT/'south_review'
RESULT = OUT/'evaluation'
KEYS = ('cut','road','blocked')


def boundary_counts(truth, support, pred):
    counts = []
    for gt, area, estimate in zip(truth, support, pred):
        reference = gt & area
        output = estimate & area
        near_ref = cv2.dilate(reference.astype(np.uint8), DISK) != 0
        near_out = cv2.dilate(output.astype(np.uint8), DISK) != 0
        counts.append([int((output & near_ref).sum()), int(output.sum()),
                       int((reference & near_out).sum()), int(reference.sum())])
    return np.asarray(counts, dtype=np.int64)


def scores(counts):
    pm, pred, rm, truth = (int(n) for n in counts)
    assert 0 <= pm <= pred and 0 <= rm <= truth and truth > 0
    p = pm / pred if pred else 0.
    r = rm / truth
    return [p, r, 2*p*r/(p+r) if p+r else 0.]


def selfcheck():
    metric_selfcheck()
    gt = np.zeros((3,12,12),bool)
    area = np.zeros_like(gt)
    pred = np.zeros_like(gt)
    gt[0,4,4] = True
    pred[0,4,6] = True
    pred[1,2,1] = True
    gt[2,3,1] = True
    pred[2,3,3] = True
    area[:,1:10,2:10] = True
    assert boundary_counts(gt,area,pred).tolist() == [[1,1,1,1],[0,0,0,0],[0,1,0,0]]
    assert scores([1,2,2,3]) == [0.5,2/3,2*(.5*(2/3))/(.5+(2/3))]


def read_reference():
    lock = load(REVIEW/'reference_lock.json')
    protocol = load(OUT/'protocol.json')
    assert digest(REVIEW/'AI独立描线.json') == lock['reference_sha256']
    assert digest(REVIEW/'panel.json') == lock['panel_sha256'] == protocol['locked_southern_panel_sha256']
    panel = load(REVIEW/'panel.json')['frames']
    by_sample = {}
    for item in panel:
        rid = item['review_id']
        filename = REVIEW/'reference_masks'/(rid+'.npz')
        assert digest(filename) == lock['mask_sha256'][rid]
        with np.load(filename) as f:
            truth, support = f['truth'],f['support']
        assert truth.shape == support.shape == (3,320,416) and not (truth & ~support).any()
        by_sample[item['sample_id']] = (rid, item['session'], truth, support)
    assert len(by_sample) == 36
    return lock,by_sample


def evaluate(seed, arm, reference):
    root = OUT/'runs'/f'{seed}_{arm}'
    state_file = root/'fine_complete.pt'
    completed = load(root/'complete.json')
    assert digest(state_file) == completed['sha256']
    state = torch.load(state_file,map_location='cpu',weights_only=True)
    assert state['signature'] == completed['signature'] and state['mode'] == 'rgb' and state['steps'] == fit.FINE_STEPS
    fit.SEED=seed
    fit.fix_seed()
    head = fit.DenseModel('rgb').cuda().eval()
    encoder = fit.encoder().cuda().eval()
    head.load_state_dict(state['head'],strict=True)
    encoder.load_state_dict(state['encoder'],strict=True)
    del state
    destination = RESULT/'predictions'/f'{seed}_{arm}'
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    total = np.zeros((3,4),np.int64)
    confusion = np.zeros((4,4),np.int64)
    with torch.inference_mode():
        for batch in fit.loader(list(reference),'fine','rgb'):
            data = fit.device(batch)
            with torch.autocast(device_type='cuda',dtype=torch.float16):
                sem,edges,_ = fit.forward(head,encoder,data,'fine')
            sem = resize(sem,(320,416))
            edges = resize(edges,(320,416))
            assert torch.isfinite(sem).all() and torch.isfinite(edges).all()
            pred_sem = sem.argmax(1).byte().cpu().numpy()
            pred_edges = (edges >= 0).cpu().numpy()
            for sample,y,psem,pe in zip(batch['id'], batch['sem'].numpy(), pred_sem, pred_edges):
                rid,session,truth,support=reference[sample]
                counts = boundary_counts(truth,support,pe)
                valid = y != 255
                matrix = np.bincount(y[valid].astype(int)*4+psem[valid],minlength=16).reshape(4,4)
                packed=pe[0].astype(np.uint8) | (pe[1].astype(np.uint8)<<1) | (pe[2].astype(np.uint8)<<2)
                assert cv2.imwrite(str(destination/(rid+'.png')),packed)
                total += counts
                confusion += matrix
                records.append(dict(review_id=rid,sample_id=sample,session=session,counts=counts.tolist(),
                                    semantic_confusion=matrix.tolist()))
    assert [r['sample_id'] for r in records] == list(reference)
    iou=np.diag(confusion)/np.maximum(confusion.sum(0)+confusion.sum(1)-np.diag(confusion),1)
    result=dict(seed=seed,arm=arm,weights_sha256=completed['sha256'],counts=total.tolist(),
                precision_recall_bf1=[scores(c) for c in total],semantic_iou=iou.tolist(),semantic_miou=float(iou.mean()),
                reference_sha256=digest(REVIEW/'AI独立描线.json'),frames=records)
    write(RESULT/f'{seed}_{arm}.json',result)
    del head,encoder
    torch.cuda.empty_cache()
    return result


def main():
    RESULT.mkdir(exist_ok=True)
    selfcheck()
    lock,ref=read_reference()
    runs={}
    for seed in SEEDS:
        for arm in ('old','restored'):
            entry = evaluate(seed,arm,ref)
            assert [r[3] for r in entry['counts']] == [lock['support'][k]['reference_pixels'] for k in KEYS]
            runs[(seed,arm)]=entry
            print('Scored',seed,arm,flush=True)
    summary={}
    for j,k in enumerate(KEYS):
        values={arm:np.asarray([runs[(seed,arm)]['precision_recall_bf1'][j] for seed in SEEDS]) for arm in ('old','restored')}
        delta=100*(values['restored']-values['old'])
        summary[k]=dict(old_mean=values['old'].mean(0).tolist(),restored_mean=values['restored'].mean(0).tolist(),
                        old_sd=values['old'].std(0,ddof=1).tolist(),restored_sd=values['restored'].std(0,ddof=1).tolist(),
                        paired_delta_pp=delta.mean(0).tolist(),paired_deltas_by_seed_pp=delta.tolist())
    semantic={arm:float(np.mean([runs[(s,arm)]['semantic_miou'] for s in SEEDS])) for arm in ('old','restored')}
    write(RESULT/'summary.json',dict(panel_size=36,recording_sessions=len({v[1] for v in ref.values()}),
            seeds=SEEDS,columns=['precision','recall','BF1'],count_fields=['matched_pred','predicted','matched_ref','reference'],
            classes=summary, semantic_mean_miou=semantic, support=lock['support'], reference_sha256=lock['reference_sha256'],
            calculation='Within each seed, pool pixels across the class-specific reviewed regions with threshold 0.5 and Euclidean tolerance 2 pixels at 416x320. Then average each metric over paired seeds.',
            panel_sha256=lock['panel_sha256'],evaluator_sha256=digest(Path(__file__))))
    print('Scored all six checkpoints on the locked southern reference.',flush=True)

if __name__=='__main__':
    main()
