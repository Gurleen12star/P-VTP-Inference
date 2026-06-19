import matplotlib.pyplot as plt
import os

os.makedirs('assets', exist_ok=True)
plt.style.use('seaborn-v0_8-whitegrid')

# 1. Rank vs Latency Pareto Plot
ranks = [4, 8, 16, 32, 64, 128]
latency = [196.36, 162.95, 238.94, 442.91, 919.15, 2501.56]

plt.figure(figsize=(8, 5))
plt.plot(ranks, latency, marker='o', linewidth=2, color='#2c3e50')
plt.axvline(x=16, color='#e74c3c', linestyle='--', label='Pareto Optimal (R=16)')
plt.title('P-VTP Execution Latency vs. Rank Constraint', fontsize=14, pad=15)
plt.xlabel('Low-Rank Dimension (R)', fontsize=12)
plt.ylabel('Latency (ms)', fontsize=12)
plt.legend()
plt.tight_layout()
plt.savefig('assets/rank_ablation.png', dpi=300)
plt.close()

# 2. Context Scaling vs Memory Plot
contexts = [8, 32, 64, 128, 256] 
ttt_mem = [6.5, 24.5, 85.0, 0, 0] # 85 triggers OOM
pvtp_mem = [2.62, 2.62, 2.62, 2.62, 2.62]

plt.figure(figsize=(8, 5))
plt.plot(contexts[:3], ttt_mem[:3], marker='x', color='#e74c3c', linewidth=2, label='Standard TTT (OOM at 64k)')
plt.plot(contexts, pvtp_mem, marker='o', color='#27ae60', linewidth=2, label='P-VTP (Flat Footprint)')
plt.axhline(y=80, color='black', linestyle=':', label='80GB VRAM Limit')
plt.title('VRAM Allocation vs. Context Length (B=4, D=4096)', fontsize=14, pad=15)
plt.xlabel('Context Length (Thousands of Tokens)', fontsize=12)
plt.ylabel('Memory (GB)', fontsize=12)
plt.legend()
plt.tight_layout()
plt.savefig('assets/memory_scaling.png', dpi=300)
plt.close()

print("Plots successfully generated in assets/")