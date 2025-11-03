# 실행 예시:
#   python seq_train_from_file_pro.py --path file.txt --epochs 200 --val_ratio 0.2 --hidden 64 --act gelu --cosine --early_stop 20

import argparse, csv, json, math, os, sys, time
from collections import OrderedDict, Counter
from typing import Tuple, List
import numpy as np

# ---------------------------- Utils ----------------------------
def detect_delim(line: str) -> str:
    if "," in line: return ","
    if "\t" in line: return "\t"
    return None  # whitespace split

def parse_line(line: str, delim: str):
    line = line.strip()
    if not line or line.startswith("#"): return None
    parts = [p for p in (line.split(delim) if delim else line.split()) if p]
    if len(parts) < 2:
        return None
    *feat_str, label_str = parts
    try:
        x = [float(v) for v in feat_str]
        y = int(float(label_str))  # "1.0" 같은 것도 허용
    except Exception:
        return None
    return np.array(x, dtype=np.float32), y

def load_dataset(path: str):
    with open(path, "r", encoding="utf-8") as f:
        # 구분자 감지(첫 유효 라인 기준)
        delim = None
        pos = f.tell()
        for l in f:
            if l.strip() and not l.strip().startswith("#"):
                delim = detect_delim(l)
                break
        f.seek(pos)

        X, Y = [], []
        for i, line in enumerate(f, 1):
            parsed = parse_line(line, delim)
            if parsed is None: 
                continue
            x, y = parsed
            X.append(x); Y.append(y)
    if not X:
        raise ValueError("유효한 데이터가 없습니다. (마지막 컬럼=레이블, 앞은 실수 특징)")
    # 길이/차원 확인
    feat_dim = len(X[0])
    for i, x in enumerate(X, 1):
        if len(x) != feat_dim:
            raise ValueError(f"{i}번째 유효 라인의 특징 차원이 다릅니다. 기대 {feat_dim}, 실제 {len(x)}")

    X = np.stack(X, axis=0).astype(np.float32)
    uniq = list(OrderedDict.fromkeys(Y))  # 등장 순서 보존
    remap = {lbl:i for i,lbl in enumerate(uniq)}
    y = np.array([remap[v] for v in Y], dtype=np.int64)
    return X, y, remap

def standardize(X, mean=None, std=None):
    if mean is None: mean = X.mean(axis=0, keepdims=True)
    if std  is None: std  = X.std(axis=0, keepdims=True)
    std = std + 1e-8
    return (X - mean) / std, mean, std

def maybe_make_dir(p):
    d = os.path.dirname(os.path.abspath(p))
    if d and not os.path.exists(d): os.makedirs(d, exist_ok=True)

# ---------------------------- Metrics ----------------------------
def accuracy(y_true, y_pred):
    return float((y_true == y_pred).mean())

def confusion_matrix(y_true, y_pred, num_classes):
    M = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        M[t, p] += 1
    return M

def precision_recall_f1_macro(y_true, y_pred, num_classes):
    M = confusion_matrix(y_true, y_pred, num_classes)
    precisions, recalls, f1s = [], [], []
    for c in range(num_classes):
        tp = M[c, c]
        fp = M[:, c].sum() - tp
        fn = M[c, :].sum() - tp
        prec = tp / (tp + fp + 1e-12)
        rec  = tp / (tp + fn + 1e-12)
        f1   = 2*prec*rec / (prec + rec + 1e-12)
        precisions.append(prec); recalls.append(rec); f1s.append(f1)
    return float(np.mean(precisions)), float(np.mean(recalls)), float(np.mean(f1s)), M

# ---------------------------- Activations ----------------------------
def relu(x):  return np.maximum(0, x)
def tanh(x):  return np.tanh(x)
def gelu(x):  # approximate
    return 0.5*x*(1.0 + np.tanh(np.sqrt(2/np.pi)*(x + 0.044715*np.power(x,3))))

ACTS = {"relu": relu, "tanh": tanh, "gelu": gelu}

# ---------------------------- Model ----------------------------
class MLP:
    def __init__(self, in_dim, h1, h2, out_dim, act="relu", init="he", seed=0):
        rng = np.random.default_rng(seed)
        self.act = ACTS[act]
        self.layers = []
        # init
        def init_w(d0, d1):
            if init.lower() == "he":
                k = np.sqrt(2.0 / d0)
            elif init.lower() == "xavier":
                k = np.sqrt(1.0 / d0)
            else:
                k = 0.02
            W = rng.normal(0, k, (d0, d1)).astype(np.float32)
            b = np.zeros((1, d1), dtype=np.float32)
            return W, b

        W1, b1 = init_w(in_dim, h1)
        W2, b2 = init_w(h1,   h2)
        W3, b3 = init_w(h2, out_dim)

        self.W1, self.b1 = W1, b1
        self.W2, self.b2 = W2, b2
        self.W3, self.b3 = W3, b3

    def forward(self, X):
        Z1 = X @ self.W1 + self.b1
        A1 = self.act(Z1)
        Z2 = A1 @ self.W2 + self.b2
        A2 = self.act(Z2)
        Z3 = A2 @ self.W3 + self.b3
        return (Z1, A1, Z2, A2, Z3)

    @staticmethod
    def softmax(logits):
        z = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / (e.sum(axis=1, keepdims=True) + 1e-12)

    def predict_proba(self, X):
        *_, Z3 = self.forward(X)
        return self.softmax(Z3)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def save(self, path, meta):
        maybe_make_dir(path)
        np.savez_compressed(path,
                            W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2,
                            W3=self.W3, b3=self.b3,
                            meta=json.dumps(meta).encode("utf-8"))

    @staticmethod
    def load(path):
        data = np.load(path, allow_pickle=True)
        meta = json.loads(bytes(data["meta"]).decode("utf-8"))
        obj = MLP(meta["in_dim"], meta["h1"], meta["h2"], meta["out_dim"],
                  act=meta["act"], init=meta["init"], seed=meta.get("seed",0))
        obj.W1[:] = data["W1"]; obj.b1[:] = data["b1"]
        obj.W2[:] = data["W2"]; obj.b2[:] = data["b2"]
        obj.W3[:] = data["W3"]; obj.b3[:] = data["b3"]
        return obj, meta

# ---------------------------- Loss & Backward ----------------------------
def cross_entropy_with_label_smoothing(probs, y, num_classes, ls=0.0, class_weight=None):
    # probs: (B,C), y: (B,)
    B, C = probs.shape
    target = np.full((B, C), fill_value=ls / (C - 1 + 1e-12), dtype=np.float32)
    target[np.arange(B), y] = 1.0 - ls
    # 클래스 가중치
    if class_weight is not None:
        w = class_weight[y].reshape(-1, 1)  # (B,1)
        loss = - (w * np.log(probs + 1e-12) * target).sum(axis=1).mean()
    else:
        loss = - (np.log(probs + 1e-12) * target).sum(axis=1).mean()
    # dlogits = probs - target (CE+softmax의 전형적 미분)
    dlogits = (probs - target) / B  # 평균
    if class_weight is not None:
        dlogits *= class_weight[y].reshape(-1, 1)
        dlogits /= (class_weight[y].mean() + 1e-12)  # 스케일 안정화
    return loss, dlogits

# ---------------------------- Training ----------------------------
def train(args):
    X, y, remap = load_dataset(args.path)

    # 표준화
    if args.no_standardize:
        X_std, mean, std = X, None, None
    else:
        X_std, mean, std = standardize(X)

    num_classes = int(y.max()) + 1
    n = X_std.shape[0]

    # 순서 보존 검증 분할: 뒤쪽 구간 val
    v = int(round(n * args.val_ratio))
    if v > 0:
        X_tr, y_tr = X_std[:-v], y[:-v]
        X_val, y_val = X_std[-v:], y[-v:]
    else:
        X_tr, y_tr = X_std, y
        X_val, y_val = None, None

    in_dim = X_tr.shape[1]
    model = MLP(in_dim, args.hidden, args.hidden2, num_classes,
                act=args.act, init=args.init, seed=args.seed)

    # 클래스 가중치(옵션)
    class_weight = None
    if args.class_weight:
        cnt = np.bincount(y_tr, minlength=num_classes).astype(np.float32)
        inv = 1.0 / (cnt + 1e-12)
        class_weight = inv / inv.mean()  # 평균 1로 정규화

    # 로깅 준비
    if args.log_csv:
        maybe_make_dir(args.log_csv)
        with open(args.log_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["epoch","train_loss","val_loss","acc","precision","recall","f1","lr"])

    # 옵티멈 설정
    lr = args.lr
    best_val = float("inf")
    best_path = args.ckpt
    no_improve = 0
    t0 = time.time()

    def step_sched(epoch):
        nonlocal lr
        if args.cosine:
            # 코사인 스케줄(에폭 기준)
            t = (epoch-1) / max(1, args.epochs)
            lr = args.lr * (0.5*(1 + math.cos(math.pi * t))*(1-args.min_lr_scale) + args.min_lr_scale)
        elif args.step_lr > 0 and epoch % args.step_lr == 0:
            lr = max(args.min_lr_scale * args.lr, lr * args.gamma)

    B = args.batch
    # --------- Epoch Loop ---------
    for ep in range(1, args.epochs + 1):
        step_sched(ep)
        # ✅ 순차 학습: 섞지 않음
        total_loss, seen = 0.0, 0

        for start in range(0, len(X_tr), B):
            xb = X_tr[start:start+B]
            yb = y_tr[start:start+B]
            (Z1, A1, Z2, A2, Z3) = model.forward(xb)
            probs = model.softmax(Z3)
            loss, dlogits = cross_entropy_with_label_smoothing(
                probs, yb, num_classes, ls=args.label_smoothing, class_weight=class_weight
            )
            total_loss += float(loss) * len(xb); seen += len(xb)

            # Backprop
            dA2 = dlogits @ model.W3.T
            dW3 = A2.T @ dlogits
            db3 = dlogits.sum(axis=0, keepdims=True)

            # act'(Z2)
            if model.act is relu:
                dZ2 = dA2 * (Z2 > 0)
            elif model.act is tanh:
                dZ2 = dA2 * (1 - np.tanh(Z2)**2)
            else:  # gelu'
                # tanh-approx의 도함수 근사
                x = Z2
                k = np.sqrt(2/np.pi)
                t = np.tanh(k*(x + 0.044715*np.power(x,3)))
                dt = (1 - t**2) * k * (1 + 0.134145*np.power(x,2))
                dZ2 = dA2 * (0.5*(1+t) + 0.5*x*dt)

            dA1 = dZ2 @ model.W2.T
            dW2 = A1.T @ dZ2
            db2 = dZ2.sum(axis=0, keepdims=True)

            # act'(Z1)
            if model.act is relu:
                dZ1 = dA1 * (Z1 > 0)
            elif model.act is tanh:
                dZ1 = dA1 * (1 - np.tanh(Z1)**2)
            else:  # gelu'
                x = Z1
                k = np.sqrt(2/np.pi)
                t = np.tanh(k*(x + 0.044715*np.power(x,3)))
                dt = (1 - t**2) * k * (1 + 0.134145*np.power(x,2))
                dZ1 = dA1 * (0.5*(1+t) + 0.5*x*dt)

            dW1 = xb.T @ dZ1
            db1 = dZ1.sum(axis=0, keepdims=True)

            # L2
            dW3 += args.wd * model.W3
            dW2 += args.wd * model.W2
            dW1 += args.wd * model.W1

            # Gradient Clipping
            if args.clip > 0:
                def clip_(g):
                    nrm = np.linalg.norm(g)
                    if nrm > args.clip:
                        g *= (args.clip / (nrm + 1e-12))
                    return g
                dW1 = clip_(dW1); db1 = clip_(db1)
                dW2 = clip_(dW2); db2 = clip_(db2)
                dW3 = clip_(dW3); db3 = clip_(db3)

            # SGD step
            model.W3 -= lr * dW3; model.b3 -= lr * db3
            model.W2 -= lr * dW2; model.b2 -= lr * db2
            model.W1 -= lr * dW1; model.b1 -= lr * db1

        train_loss = total_loss / max(1, seen)

        # Eval
        def eval_block(Xe, ye):
            probs = model.predict_proba(Xe)
            loss, _ = cross_entropy_with_label_smoothing(
                probs, ye, num_classes, ls=args.label_smoothing, class_weight=class_weight if args.weight_in_val else None
            )
            pred = probs.argmax(axis=1)
            acc = accuracy(ye, pred)
            prec, rec, f1, M = precision_recall_f1_macro(ye, pred, num_classes)
            return float(loss), float(acc), float(prec), float(rec), float(f1), M

        if X_val is not None:
            val_loss, acc, prec, rec, f1, M = eval_block(X_val, y_val)
        else:
            # 검증 없으면 전체로 측정(참고용)
            val_loss, acc, prec, rec, f1, M = eval_block(X_tr, y_tr)

        # 로그
        if args.log_csv:
            with open(args.log_csv, "a", encoding="utf-8", newline="") as f:
                csv.writer(f).writerow([ep, train_loss, val_loss, acc, prec, rec, f1, lr])

        if ep == 1 or ep % args.print_every == 0 or ep == args.epochs:
            print(f"[{ep:4d}/{args.epochs}] "
                  f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
                  f"acc={acc*100:.2f}%  f1={f1*100:.2f}%  lr={lr:.5f}")

        # 체크포인트 & 조기 종료
        improved = val_loss < best_val - 1e-9
        if improved:
            best_val = val_loss
            no_improve = 0
            meta = dict(
                in_dim=in_dim, out_dim=num_classes, h1=args.hidden, h2=args.hidden2,
                act=args.act, init=args.init, seed=args.seed,
                mean=(None if mean is None else mean.astype(np.float32)),
                std =(None if std  is None else std.astype(np.float32)),
                remap=remap, epoch=ep
            )
            if best_path:
                model.save(best_path, meta)
        else:
            no_improve += 1
            if args.early_stop > 0 and no_improve >= args.early_stop:
                print(f"Early stopping at epoch {ep} (best val_loss={best_val:.4f}).")
                break

    elapsed = time.time() - t0
    print(f"Done. Elapsed {elapsed:.2f}s, best_val={best_val:.4f}")
    # 최종 리포트(검증/전체)
    if X_val is not None:
        val_loss, acc, prec, rec, f1, M = eval_block(X_val, y_val)
        print("Validation confusion matrix:\n", M)
    else:
        val_loss, acc, prec, rec, f1, M = eval_block(X_tr, y_tr)
        print("Train confusion matrix:\n", M)

    # 예측 저장(옵션)
    if args.save_pred:
        maybe_make_dir(args.save_pred)
        targetX = X_val if X_val is not None else X_tr
        targetY = y_val if X_val is not None else y_tr
        probs = model.predict_proba(targetX)
        pred = probs.argmax(axis=1)
        with open(args.save_pred, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["index","true","pred","conf"])
            for i, (t, p) in enumerate(zip(targetY, pred)):
                w.writerow([i, int(t), int(p), float(probs[i, p])])
        print(f"Saved predictions to {args.save_pred}")

    # 레이블 맵핑 저장
    if args.label_json:
        maybe_make_dir(args.label_json)
        with open(args.label_json, "w", encoding="utf-8") as f:
            json.dump(remap, f, ensure_ascii=False, indent=2)
        print(f"Saved label map to {args.label_json}")

def infer(args):
    # 체크포인트 로드
    model, meta = MLP.load(args.ckpt)
    # 데이터 로드 & 표준화 동일 적용
    X, y, remap = load_dataset(args.path)
    mean = meta.get("mean"); std = meta.get("std")
    if mean is None or std is None:
        Xs = X
    else:
        Xs, _, _ = standardize(X, np.array(mean), np.array(std))
    probs = model.predict_proba(Xs)
    pred = probs.argmax(axis=1)
    acc = accuracy(y, pred)
    print(f"[Infer] accuracy={acc*100:.2f}%  on {len(y)} samples.")
    if args.save_pred:
        maybe_make_dir(args.save_pred)
        with open(args.save_pred, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f); w.writerow(["index","true","pred","conf"])
            for i,(t,p) in enumerate(zip(y,pred)):
                w.writerow([i,int(t),int(p),float(probs[i,p])])
        print(f"Saved predictions to {args.save_pred}")

# ---------------------------- CLI ----------------------------
def build_parser():
    ap = argparse.ArgumentParser(description="Sequential (order-preserving) trainer from file.txt")
    ap.add_argument("--path", type=str, default="file.txt", help="입력 데이터 파일 경로")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-2)
    ap.add_argument("--min_lr_scale", type=float, default=0.05, help="코사인/스텝 하한 비율")
    ap.add_argument("--wd", type=float, default=1e-4, help="L2 weight decay")
    ap.add_argument("--clip", type=float, default=1.0, help="gradient global-norm clip (0=off)")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--hidden2", type=int, default=64)
    ap.add_argument("--act", type=str, default="gelu", choices=list(ACTS.keys()))
    ap.add_argument("--init", type=str, default="he", choices=["he","xavier"])
    ap.add_argument("--seed", type=int, default=3)

    ap.add_argument("--val_ratio", type=float, default=0.2, help="뒤쪽 비율을 검증 세트로 (순서 보존)")
    ap.add_argument("--no_standardize", action="store_true", help="표준화 비활성화")

    ap.add_argument("--label_smoothing", type=float, default=0.0)
    ap.add_argument("--class_weight", action="store_true", help="클래스 가중치 자동 적용")
    ap.add_argument("--weight_in_val", action="store_true", help="검증에도 class weight 적용")

    ap.add_argument("--cosine", action="store_true", help="코사인 스케줄 사용")
    ap.add_argument("--step_lr", type=int, default=0, help="스텝 스케줄 주기(에폭). 0이면 사용 안 함")
    ap.add_argument("--gamma", type=float, default=0.5, help="스텝 스케줄 감쇠율")

    ap.add_argument("--early_stop", type=int, default=30, help="조기 종료 patience (0=off)")
    ap.add_argument("--print_every", type=int, default=20)

    ap.add_argument("--ckpt", type=str, default="checkpoints/best_model.npz")
    ap.add_argument("--log_csv", type=str, default="logs/train_log.csv")
    ap.add_argument("--save_pred", type=str, default="logs/pred_val.csv")
    ap.add_argument("--label_json", type=str, default="logs/label_map.json")

    ap.add_argument("--infer", action="store_true", help="학습 없이 ckpt로 추론만")
    return ap

def main():
    args = build_parser().parse_args()
    np.random.seed(args.seed)
    if args.infer:
        if not os.path.exists(args.ckpt):
            print(f"체크포인트가 없습니다: {args.ckpt}", file=sys.stderr); sys.exit(1)
        infer(args)
    else:
        train(args)

if __name__ == "__main__":
    main()