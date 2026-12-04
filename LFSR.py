from time import perf_counter
import numpy as np


class LFSR:
    def __init__(self, f):
        self.m = f.bit_length() - 1
        self.reg = 1
        self.mask = f & ((1 << self.m) - 1)
    def step(self):
        reg = self.reg

        filtered = self.reg & self.mask
        
        feedback = filtered.bit_count() & 1

        self.reg = (feedback << (self.m - 1)) | (reg >> 1)
        return (reg, reg & 1)


def Directtest(f):
    if f < 2:
        raise ValueError("f must encode a polynomial of degree at least 1")
    lfsr = LFSR(f)
    N = (1 << lfsr.m) - 1

    s = 0
    for t in range(N):
        s = (s << 1) | lfsr.step()[1]
        if lfsr.reg == 1 and t < N - 1:
            return False

    if lfsr.reg != 1:
        return False
    
    mask = (1 << N) - 1
    for tau in range(1, N // 2 + 1):
        shifted = ((s << tau) & mask) | (s >> (N - tau))

        xor_result = s ^ shifted

        if (N - 2*xor_result.bit_count() != -1):
            return False

    return True

def FFTtest(f):
    if f < 2:
        raise ValueError("f must encode a polynomial of degree at least 1")
    lfsr = LFSR(f)
    N = (1 << lfsr.m) - 1


    v = np.empty(N, dtype=np.float64)
    for t in range(N):
        v[t] = 1 - 2 * lfsr.step()[1]

        if (lfsr.reg == 1 and t < N - 1):
            return False

   
    if lfsr.reg != 1:
        return False

    V = np.fft.rfft(v)
    correlation = np.fft.irfft(abs(V) ** 2, n = N)


    if round(correlation[0]) != N:
        return False
    
    return bool(np.all(np.rint(correlation[1: N//2 + 1]) == -1))


def run(degree, method):
    start = perf_counter()

    tester = Directtest if method == "Direct" else FFTtest if method == "FFT" else None

    if (tester == None):
        raise NameError("UnSupported Method")
    if (degree < 1 or degree > 16):
        raise ValueError("UnSupported degree")

    count = 0
    leading = 1 << degree
    for f in range(leading + 1, 2 * leading, 2):
        if tester(f):
            count += 1

    end = perf_counter()

    return count, end-start


if __name__ == "__main__":

    for degree in [15, 16]:
        for method in ["Direct", "FFT"]:

            result, T = run(degree, method)
            
            print(f"{degree}차 | {method} | {result}개 | {T:.3f}초 경과")