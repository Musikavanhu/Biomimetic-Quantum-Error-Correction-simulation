import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

def get_bio_H(L):
    P = np.zeros((2*L, L*L), dtype=int)
    for i in range(L):
        for j in range(L):
            col = i*L + j
            P[i, col] = 1
            P[L+j, col] = 1
    return np.hstack((P, np.eye(2*L, dtype=int)))

def get_random_ldpc_swapped(L):
    P = np.zeros((2*L, L*L), dtype=int)
    for i in range(L):
        for j in range(L):
            col = i*L + j
            P[i, col] = 1
            P[L+j, col] = 1
            
    np.random.seed(42)
    edges = np.argwhere(P == 1)
    num_edges = len(edges)
    
    for _ in range(num_edges * 10):
        idx1, idx2 = np.random.choice(num_edges, 2, replace=False)
        r1, c1 = edges[idx1]
        r2, c2 = edges[idx2]
        
        if r1 != r2 and c1 != c2 and P[r1, c2] == 0 and P[r2, c1] == 0:
            P[r1, c1] = 0
            P[r2, c2] = 0
            P[r1, c2] = 1
            P[r2, c1] = 1
            edges[idx1] = [r1, c2]
            edges[idx2] = [r2, c1]
            
    return np.hstack((P, np.eye(2*L, dtype=int)))

def min_sum_decode_H(y, sigma, H, max_iter=15):
    N_checks, N_vars = H.shape
    L_int = 2.0 * y / (sigma**2)
    
    V = np.zeros((N_vars, N_checks))
    C = np.zeros((N_checks, N_vars))
    
    check_adj = [np.where(H[c, :] == 1)[0] for c in range(N_checks)]
    var_adj = [np.where(H[:, v] == 1)[0] for v in range(N_vars)]
    
    for v in range(N_vars):
        for c in var_adj[v]:
            V[v, c] = L_int[v]
            
    for iteration in range(max_iter):
        for c in range(N_checks):
            neighbors = check_adj[c]
            for v in neighbors:
                sign = 1
                min_mag = 1e9
                for v_other in neighbors:
                    if v_other != v:
                        val = V[v_other, c]
                        if val == 0:
                            sign = 0
                            min_mag = 0
                        else:
                            sign *= np.sign(val)
                            min_mag = min(min_mag, np.abs(val))
                C[c, v] = sign * min_mag
                
        for v in range(N_vars):
            for c in var_adj[v]:
                msg_sum = 0
                for c_other in var_adj[v]:
                    if c_other != c:
                        msg_sum += C[c_other, v]
                V[v, c] = L_int[v] + msg_sum
                
        Q = L_int + np.sum(C, axis=0)
        x_hat = (Q < 0).astype(int)
        
        all_zero = True
        for c in range(N_checks):
            syn = sum(x_hat[v] for v in check_adj[c]) % 2
            if syn != 0:
                all_zero = False
                break
        if all_zero:
            break
            
    Q = L_int + np.sum(C, axis=0)
    x_hat = (Q < 0).astype(int)
    return x_hat

def run_scale_simulation():
    Ls = [4, 10, 20] # N = 24, 120, 440
    ebno_dbs = np.linspace(1, 8, 8)
    trials = 300
    
    plt.figure(figsize=(15, 5))
    
    for idx, L in enumerate(Ls):
        N = L*L + 2*L
        K = L*L
        Rate = K / N
        trials = 300 if N < 100 else (100 if N < 200 else 30)
        print(f"\nEvaluating Scale: L={L}, N={N}, K={K}, Rate={Rate:.3f}, Trials={trials}")
        
        H_bio = get_bio_H(L)
        H_rand = get_random_ldpc_swapped(L)
        
        wer_bio = []
        wer_rand = []
        
        for ebno_db in ebno_dbs:
            ebno = 10**(ebno_db / 10)
            sigma = np.sqrt(1.0 / (2 * Rate * ebno))
            
            err_bio = 0
            err_rand = 0
            
            # Using all-zero codeword
            x = np.ones(N)
            
            for _ in range(trials):
                y = x + np.random.normal(0, sigma, N)
                
                hat_bio = min_sum_decode_H(y, sigma, H_bio)
                if np.sum(hat_bio) > 0:
                    err_bio += 1
                    
                hat_rand = min_sum_decode_H(y, sigma, H_rand)
                if np.sum(hat_rand) > 0:
                    err_rand += 1
                    
            wer_bio.append(err_bio / trials)
            wer_rand.append(err_rand / trials)
            print(f"  EbN0: {ebno_db} dB | Bio WER: {wer_bio[-1]:.3f} | Rand WER: {wer_rand[-1]:.3f}")
            
        plt.subplot(1, 3, idx+1)
        plt.plot(ebno_dbs, np.maximum(wer_bio, 1e-4), 'g-^', label='Biomimetic QEC')
        plt.plot(ebno_dbs, np.maximum(wer_rand, 1e-4), 'k-x', label='Random LDPC')
        plt.yscale('log')
        plt.ylim(1e-3, 1.0)
        plt.title(f'N = {N} (K = {K}, R = {Rate:.2f})')
        plt.xlabel('$E_b/N_0$ (dB)')
        if idx == 0:
            plt.ylabel('Word Error Rate (WER)')
        plt.grid(True, which='both', linestyle='--', alpha=0.7)
        plt.legend()
        
    plt.tight_layout()
    plt.savefig('scale_dependence.png', dpi=300)
    print("\nScale dependence plot saved.")

if __name__ == "__main__":
    run_scale_simulation()
