import numpy as np
import matplotlib.pyplot as plt
import time
import warnings
warnings.filterwarnings("ignore")

def get_random_ldpc_matched_degree():
    np.random.seed(42)
    while True:
        P = np.zeros((8, 16), dtype=int)
        row_sockets = np.repeat(np.arange(8), 4)
        np.random.shuffle(row_sockets)
        valid = True
        idx = 0
        for c in range(16):
            r1, r2 = row_sockets[idx], row_sockets[idx+1]
            idx += 2
            if r1 == r2 or P[r1, c] == 1 or P[r2, c] == 1:
                valid = False
                break
            P[r1, c] = 1
            P[r2, c] = 1
        if valid:
            H = np.hstack((P, np.eye(8, dtype=int)))
            G = np.hstack((np.eye(16, dtype=int), P.T))
            return H, G

H_rand, G_rand = get_random_ldpc_matched_degree()

H_bio = np.zeros((8, 24), dtype=int)
for i in range(4):
    H_bio[i, [i*4, i*4+1, i*4+2, i*4+3, 16+i]] = 1
for j in range(4):
    H_bio[4+j, [j, j+4, j+8, j+12, 20+j]] = 1

P_ham = np.array([
    [1, 1, 0, 1],
    [1, 0, 1, 1],
    [0, 1, 1, 1]
])
G_ham = np.hstack((np.eye(4, dtype=int), P_ham.T))
H_ham = np.hstack((P_ham, np.eye(3, dtype=int)))

def encode_bio(msg):
    grid = msg.reshape((4, 4))
    row_p = np.sum(grid, axis=1) % 2
    col_p = np.sum(grid, axis=0) % 2
    return np.concatenate((msg, row_p, col_p))

def encode_rand(msg):
    return (msg @ G_rand) % 2

def encode_hamming(msg):
    cw = np.zeros(28, dtype=int)
    for i in range(4):
        cw[i*7:i*7+7] = (msg[i*4:i*4+4] @ G_ham) % 2
    return cw

def decode_hamming(y_hard):
    msg_hat = np.zeros(16, dtype=int)
    for i in range(4):
        y = y_hard[i*7:i*7+7].copy()
        s = (H_ham @ y) % 2
        s_val = s[0]*4 + s[1]*2 + s[2]
        if s_val != 0:
            for j in range(7):
                if H_ham[0,j]*4 + H_ham[1,j]*2 + H_ham[2,j] == s_val:
                    y[j] ^= 1
                    break
        msg_hat[i*4:i*4+4] = y[:4]
    return msg_hat

def min_sum_decode_H(y, sigma, H, max_iter=10):
    N_checks, N_vars = H.shape
    L = 2.0 * y / (sigma**2)
    
    V = np.zeros((N_vars, N_checks))
    C = np.zeros((N_checks, N_vars))
    
    check_adj = [np.where(H[c, :] == 1)[0] for c in range(N_checks)]
    var_adj = [np.where(H[:, v] == 1)[0] for v in range(N_vars)]
    
    for v in range(N_vars):
        for c in var_adj[v]:
            V[v, c] = L[v]
            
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
                V[v, c] = L[v] + msg_sum
                
        Q = L + np.sum(C, axis=0)
        x_hat = (Q < 0).astype(int)
        
        all_zero = True
        for c in range(N_checks):
            syn = sum(x_hat[v] for v in check_adj[c]) % 2
            if syn != 0:
                all_zero = False
                break
        if all_zero:
            break
            
    Q = L + np.sum(C, axis=0)
    x_hat = (Q < 0).astype(int)
    return x_hat[:16]

def run_simulation():
    print("="*105)
    print(" BIOMIMETIC ERROR MITIGATION IN DECENTRALIZED NETWORKS")
    print(" Translating Quantum Error Correction Logic to Classical Systems Architecture")
    print("="*105)
    print("Parameters:")
    print(f"{'Architecture':<20} | {'Nodes (N)':<10} | {'Rate (R)':<10} | {'Est. Compute (Ops/Block)':<25}")
    print("-" * 75)
    print(f"{'No Recovery':<20} | {'16':<10} | {'1.00':<10} | {'~16 O(1) Thresholds':<25}")
    print(f"{'Naive Majority Vote':<20} | {'48':<10} | {'0.33':<10} | {'~64 O(1) Linear':<25}")
    print(f"{'Hamming [7,4]':<20} | {'28':<10} | {'0.57':<10} | {'~128 O(1) Algebraic':<25}")
    print(f"{'Random LDPC':<20} | {'24':<10} | {'0.67':<10} | {'~800 Iterative (BP)':<25}")
    print(f"{'Biomimetic QEC':<20} | {'24':<10} | {'0.67':<10} | {'~800 Iterative (BP)':<25}")
    print("\nRunning Simulation across Eb/N0... (2000 trials per point)")
    
    ebno_dbs = np.linspace(0, 10, 11)
    trials = 2000
    
    results = {
        'no': {'ber': [], 'wer': []},
        'maj': {'ber': [], 'wer': []},
        'ham': {'ber': [], 'wer': []},
        'rand': {'ber': [], 'wer': []},
        'bio': {'ber': [], 'wer': []}
    }
    
    print("-" * 105)
    print(f"{'Eb/N0 (dB)':<12} | {'No Recov WER':<15} | {'Maj Vote WER':<15} | {'Hamming WER':<15} | {'Rand LDPC WER':<15} | {'Biomimetic WER':<15}")
    print("-" * 105)
    
    np.random.seed(42)
    
    for ebno_db in ebno_dbs:
        ebno = 10**(ebno_db / 10)
        
        s_no = np.sqrt(1.0 / (2 * 1.0 * ebno))
        s_maj = np.sqrt(1.0 / (2 * (1/3) * ebno))
        s_ham = np.sqrt(1.0 / (2 * (4/7) * ebno))
        s_bio = np.sqrt(1.0 / (2 * (2/3) * ebno))
        s_rand = s_bio
        
        err_w = {k: 0 for k in results}
        err_b = {k: 0 for k in results}
        
        for _ in range(trials):
            msg = np.random.randint(0, 2, 16)
            
            # No Recovery
            x_no = 1 - 2*msg
            y_no = x_no + np.random.normal(0, s_no, 16)
            hat_no = (y_no < 0).astype(int)
            err_w['no'] += not np.array_equal(hat_no, msg)
            err_b['no'] += np.sum(hat_no != msg)
            
            # Majority Vote
            msg_rep = np.repeat(msg, 3)
            x_maj = 1 - 2*msg_rep
            y_maj = x_maj + np.random.normal(0, s_maj, 48)
            y_maj_comb = y_maj.reshape(16, 3).sum(axis=1)
            hat_maj = (y_maj_comb < 0).astype(int)
            err_w['maj'] += not np.array_equal(hat_maj, msg)
            err_b['maj'] += np.sum(hat_maj != msg)
            
            # Hamming
            cw_ham = encode_hamming(msg)
            x_ham = 1 - 2*cw_ham
            y_ham = x_ham + np.random.normal(0, s_ham, 28)
            hat_hard_ham = (y_ham < 0).astype(int)
            hat_ham = decode_hamming(hat_hard_ham)
            err_w['ham'] += not np.array_equal(hat_ham, msg)
            err_b['ham'] += np.sum(hat_ham != msg)
            
            # Rand LDPC
            cw_rand = encode_rand(msg)
            x_rand = 1 - 2*cw_rand
            y_rand = x_rand + np.random.normal(0, s_rand, 24)
            hat_rand = min_sum_decode_H(y_rand, s_rand, H_rand)
            err_w['rand'] += not np.array_equal(hat_rand, msg)
            err_b['rand'] += np.sum(hat_rand != msg)
            
            # Biomimetic QEC
            cw_bio = encode_bio(msg)
            x_bio = 1 - 2*cw_bio
            y_bio = x_bio + np.random.normal(0, s_bio, 24)
            hat_bio = min_sum_decode_H(y_bio, s_bio, H_bio)
            err_w['bio'] += not np.array_equal(hat_bio, msg)
            err_b['bio'] += np.sum(hat_bio != msg)
            
        for k in results:
            results[k]['wer'].append(err_w[k] / trials)
            results[k]['ber'].append(err_b[k] / (trials * 16))
            
        print(f"{ebno_db:<12.1f} | {results['no']['wer'][-1]:<15.3f} | {results['maj']['wer'][-1]:<15.3f} | {results['ham']['wer'][-1]:<15.3f} | {results['rand']['wer'][-1]:<15.3f} | {results['bio']['wer'][-1]:<15.3f}")
        
    print("-" * 105)
    
    plt.figure(figsize=(14, 6))
    
    def safe_log(arr):
        return np.maximum(arr, 1e-5)
    
    plt.subplot(1, 2, 1)
    plt.plot(ebno_dbs, safe_log(results['no']['wer']), 'r--o', label='No Recovery (R=1)')
    plt.plot(ebno_dbs, safe_log(results['maj']['wer']), 'c-s', label='Maj Vote (R=1/3)')
    plt.plot(ebno_dbs, safe_log(results['ham']['wer']), 'm-d', label='Hamming (R=0.57)')
    plt.plot(ebno_dbs, safe_log(results['rand']['wer']), 'k-x', label='Rand LDPC (R=0.67)')
    plt.plot(ebno_dbs, safe_log(results['bio']['wer']), 'g-^', label='Biomimetic QEC (R=0.67)')
    
    plt.yscale('log')
    plt.ylim(5e-4, 1.5)
    plt.title('Word Error Rate (WER) vs $E_b/N_0$')
    plt.xlabel('$E_b/N_0$ (dB)')
    plt.ylabel('WER')
    plt.grid(True, which='both', linestyle='--', alpha=0.7)
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(ebno_dbs, safe_log(results['no']['ber']), 'r--o', label='No Recovery (R=1)')
    plt.plot(ebno_dbs, safe_log(results['maj']['ber']), 'c-s', label='Maj Vote (R=1/3)')
    plt.plot(ebno_dbs, safe_log(results['ham']['ber']), 'm-d', label='Hamming (R=0.57)')
    plt.plot(ebno_dbs, safe_log(results['rand']['ber']), 'k-x', label='Rand LDPC (R=0.67)')
    plt.plot(ebno_dbs, safe_log(results['bio']['ber']), 'g-^', label='Biomimetic QEC (R=0.67)')
    
    plt.yscale('log')
    plt.ylim(5e-5, 0.5)
    plt.title('Bit Error Rate (BER) vs $E_b/N_0$')
    plt.xlabel('$E_b/N_0$ (dB)')
    plt.ylabel('BER')
    plt.grid(True, which='both', linestyle='--', alpha=0.7)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('recovery_vs_noise_updated.png', dpi=300)
    print("\nUpdated plot saved to 'recovery_vs_noise_updated.png'.")

if __name__ == "__main__":
    run_simulation()
