"""Генерує список запусків каскаду. Виводить run_list.txt (по одній команді на рядок).

Етапи експерименту:
  A: MLP + Fashion-MNIST, усі 6 оптимізаторів x 5 регуляризацій x 8 значень η x 3 seeds
  B: CNN + CIFAR-10 (частина тренувальної вибірки), 2 оптимізатори x 3 регуляризації x 8 η x 2 seeds
  C: CNN + CIFAR-100 (частина тренувальної вибірки), та сама сітка, що в етапі B
  D: CNN + Fashion-MNIST (контрольний експеримент для Н3), та сама сітка, що в етапі B
"""
import sys

LRS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.5, 1.0]
STAGES = {
    "A": dict(dataset="fmnist", arch="mlp", opts=["sgd", "sgdm", "rmsprop", "adagrad", "adam", "adamw"],
              regs=["none", "l2", "dropout", "bn", "aug"], seeds=[0, 1, 2], epochs=10, train_n=0),
    "B": dict(dataset="cifar10", arch="cnn", opts=["sgdm", "adam"],
              regs=["none", "bn", "l2"], seeds=[0, 1], epochs=10, train_n=20000),
    "C": dict(dataset="cifar100", arch="cnn", opts=["sgdm", "adam"],
              regs=["none", "bn", "l2"], seeds=[0, 1], epochs=10, train_n=20000),
    "D": dict(dataset="fmnist", arch="cnn", opts=["sgdm", "adam"],
              regs=["none", "bn", "l2"], seeds=[0, 1], epochs=10, train_n=20000),
}

def main(stages):
    lines = []
    for s in stages:
        c = STAGES[s]
        for opt in c["opts"]:
            for reg in c["regs"]:
                for lr in LRS:
                    for seed in c["seeds"]:
                        lines.append(
                            f"python train.py --dataset {c['dataset']} --arch {c['arch']} --opt {opt} "
                            f"--lr {lr} --reg {reg} --seed {seed} --epochs {c['epochs']} "
                            f"--train_n {c['train_n']} --out_dir runs")
    with open("run_list.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"запусків: {len(lines)} -> run_list.txt")

if __name__ == "__main__":
    main(sys.argv[1:] or ["A"])
