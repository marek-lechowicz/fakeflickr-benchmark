"""Sanity check: run the official TruFor checkpoint on DSO-1 and compare
against the numbers reported in the CVPR 2023 paper (Tab. 1 and Tab. 2):
  detection    AUC 0.984, balanced Acc 0.930
  localization F1_best 0.973, F1_th0.5 0.930
Reuses the DSO-1 copy downloaded for the FakeShield evaluation.
DSO-1 mask convention: tampered region is BLACK on white background,
so GT tampered = pixel < 128 (inverted w.r.t. the FakeFlickr masks).

Supports the DSO-1 sanity check cited in "Recursive generative inpainting
detection" (main paper).
"""
import sys, os
import csv
import numpy as np
from tqdm import tqdm
from PIL import Image

import torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, average_precision_score, matthews_corrcoef

path = os.path.dirname(os.path.realpath(__file__))
if path not in sys.path:
    sys.path.insert(0, path)

from lib.config import config, update_config
from lib.utils import get_model
from dataset.dataset_test import TestDataset
import argparse
from metrics import computeLocalizationMetrics

gpu = 0
device = 'cuda:%d' % gpu if gpu >= 0 else 'cpu'

DSO_ROOT = "/absolute/path/to/fake_flickr_sota/FakeShield/dataset/tifs-database/tifs-database/DSO-1"
MASK_ROOT = "/absolute/path/to/fake_flickr_sota/FakeShield/dataset/tifs-database/tifs-database/DSO-1-Fake-Images-Masks"

fake_files = sorted([os.path.join(DSO_ROOT, f) for f in os.listdir(DSO_ROOT) if f.startswith("splicing-") and f.endswith(".png")])
real_files = sorted([os.path.join(DSO_ROOT, f) for f in os.listdir(DSO_ROOT) if f.startswith("normal-") and f.endswith(".png")])
print(f"DSO-1: {len(fake_files)} fake (splicing), {len(real_files)} real (normal)")

parser = argparse.ArgumentParser()
parser.add_argument('-exp', '--experiment', type=str, default='trufor_ph3')
parser.add_argument('opts', default=None, nargs=argparse.REMAINDER)
args = parser.parse_args(['TEST.MODEL_FILE', '/absolute/path/to/fake_flickr_sota/TruFor/test_docker/weights/trufor.pth.tar'])
update_config(config, args)

print('=> loading TruFor model...')
checkpoint = torch.load(config.TEST.MODEL_FILE, map_location=device)
model = get_model(config)
model.load_state_dict(checkpoint['state_dict'])
model = model.to(device)
model.eval()


def extract_trufor(list_img):
    dataset = TestDataset(list_img=list_img)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1)
    results = []
    with torch.no_grad():
        for index, (rgb, pth) in enumerate(tqdm(loader, desc="Inference", leave=False)):
            img_path = pth[0]
            try:
                rgb = rgb.to(device)
                pred, conf, det, npp = model(rgb, save_np=False)
                det_sig = torch.sigmoid(det).item()
                pred_map = torch.squeeze(pred, 0)
                pred_map = F.softmax(pred_map, dim=0)[1].cpu().numpy()
                h, w = rgb.shape[2:]
                pred_map = pred_map[:h, :w]
                results.append({'path': img_path, 'score': det_sig, 'map': pred_map})
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
    return results


print("Processing Real images...")
real_results = extract_trufor(real_files)
print("Processing Fake images...")
fake_results = extract_trufor(fake_files)

# Detection metrics
y_true = [0] * len(real_results) + [1] * len(fake_results)
y_scores = [r['score'] for r in real_results] + [r['score'] for r in fake_results]
y_pred = [1 if s > 0.5 else 0 for s in y_scores]

test_auc = roc_auc_score(y_true, y_scores)
test_acc = accuracy_score(y_true, y_pred)  # balanced set -> equals balanced accuracy
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
average_precision = average_precision_score(y_true, y_scores)
mcc = matthews_corrcoef(y_true, y_pred)

# Localization metrics on fake images
f1_best_list, f1_th_list, iou_best_list, iou_th_list = [], [], [], []
image_records = []

print("Computing Localization Metrics...")
for res in tqdm(fake_results, desc="Localization", leave=False):
    base_name = os.path.basename(res['path'])
    mask_path = os.path.join(MASK_ROOT, base_name)
    f1_best, f1_th, iou_best, iou_th = (float('nan'),) * 4
    if os.path.exists(mask_path):
        gt_np = np.array(Image.open(mask_path).convert('L'))
        gt_np = (gt_np < 128).astype(bool)  # DSO-1: tampered region is black
        p_map = res['map']
        if p_map.shape != gt_np.shape:
            import cv2
            p_map = cv2.resize(p_map, (gt_np.shape[1], gt_np.shape[0]), interpolation=cv2.INTER_LINEAR)
        f1_best, f1_th, iou_best, iou_th = computeLocalizationMetrics(p_map, gt_np)
        if not np.isnan(f1_best): f1_best_list.append(f1_best)
        if not np.isnan(f1_th): f1_th_list.append(f1_th)
        if not np.isnan(iou_best): iou_best_list.append(iou_best)
        if not np.isnan(iou_th): iou_th_list.append(iou_th)
    else:
        print(f"WARNING: missing mask {mask_path}")
    image_records.append({'path': res['path'], 'label': 1, 'det_score': res['score'],
                          'f1_best': f1_best, 'f1_th_0.5': f1_th, 'iou_best': iou_best, 'iou_th_0.5': iou_th})

for res in real_results:
    image_records.append({'path': res['path'], 'label': 0, 'det_score': res['score'],
                          'f1_best': float('nan'), 'f1_th_0.5': float('nan'),
                          'iou_best': float('nan'), 'iou_th_0.5': float('nan')})

with open("trufor_dso1_sanity_results.csv", 'w', newline='') as f_csv:
    writer = csv.DictWriter(f_csv, fieldnames=['path', 'label', 'det_score', 'f1_best', 'f1_th_0.5', 'iou_best', 'iou_th_0.5'])
    writer.writeheader()
    for record in image_records:
        writer.writerow(record)

report = f'''Dataset: DSO-1 sanity check (official TruFor weights, zero-shot)
  test_acc: {test_acc:.4f}   (paper balanced Acc: 0.930)
  test_auc: {test_auc:.4f}   (paper AUC: 0.984)
  precision: {precision:.4f}
  recall: {recall:.4f}
  average_precision: {average_precision:.4f}
  mcc: {mcc:.4f}
  localization_f1_best: {np.mean(f1_best_list):.4f}   (paper: 0.973)
  localization_f1_th_0.5: {np.mean(f1_th_list):.4f}   (paper: 0.930)
  localization_iou_best: {np.mean(iou_best_list):.4f}
  localization_iou_th_0.5: {np.mean(iou_th_list):.4f}
'''
print(report)
with open("trufor_dso1_sanity_results.txt", "w") as out_f:
    out_f.write(report)
print('Done. Results saved to trufor_dso1_sanity_results.txt')