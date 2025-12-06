# check_gpu.py
import torch

print("="*60)
print("GPU 호환성 확인")
print("="*60)

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU name: {torch.cuda.get_device_name(0)}")
    
    # Compute capability 확인
    major = torch.cuda.get_device_capability(0)[0]
    minor = torch.cuda.get_device_capability(0)[1]
    print(f"Compute capability: sm_{major}{minor}")
    
    # 간단한 GPU 연산 테스트
    try:
        x = torch.randn(1000, 1000).cuda()
        y = torch.matmul(x, x)
        print("\n✓ GPU 연산 테스트 성공!")
    except Exception as e:
        print(f"\n✗ GPU 연산 실패: {e}")
else:
    print("\n✗ CUDA not available")

print("="*60)