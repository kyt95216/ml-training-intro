import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# 시각화 설정
plt.rcParams['figure.figsize'] = (14, 10)
plt.rcParams['font.size'] = 11

# Prior 설정: Gamma(α=2, β=1)
# 사전 믿음: 시간당 평균 2명 정도 방문할 것 같지만 불확실함
alpha_prior = 2
beta_prior = 1

# λ 값의 범위
lambda_range = np.linspace(0, 15, 1000)

# Prior 분포
prior = stats.gamma(a=alpha_prior, scale=1/beta_prior)

# 관측 데이터 시나리오들
scenarios = [
    {"name": "관측 전 (Prior)", "observations": [], "color": "blue"},
    {"name": "1시간 관측: 3명", "observations": [3], "color": "green"},
    {"name": "3시간 관측: 3, 5, 4명", "observations": [3, 5, 4], "color": "orange"},
    {"name": "10시간 관측", "observations": [3, 5, 4, 6, 5, 7, 4, 5, 6, 5], "color": "red"}
]

# 그래프 생성
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for idx, scenario in enumerate(scenarios):
    ax = axes[idx]

    # Posterior 계산
    n = len(scenario["observations"])
    sum_x = sum(scenario["observations"])

    alpha_post = alpha_prior + sum_x
    beta_post = beta_prior + n

    if n == 0:
        # Prior만 그림
        ax.plot(lambda_range, prior.pdf(lambda_range),
                linewidth=3, color=scenario["color"], label='Prior')
        ax.fill_between(lambda_range, prior.pdf(lambda_range),
                        alpha=0.3, color=scenario["color"])
    else:
        # Prior와 Posterior 함께 그림
        posterior = stats.gamma(a=alpha_post, scale=1/beta_post)

        ax.plot(lambda_range, prior.pdf(lambda_range),
                linewidth=2, color='lightgray', linestyle='--', label='Prior')
        ax.plot(lambda_range, posterior.pdf(lambda_range),
                linewidth=3, color=scenario["color"], label='Posterior')
        ax.fill_between(lambda_range, posterior.pdf(lambda_range),
                        alpha=0.3, color=scenario["color"])

        # True mean 표시
        true_mean = sum_x / n if n > 0 else 0
        ax.axvline(true_mean, color='black', linestyle=':',
                  linewidth=2, label=f'관측 평균: {true_mean:.2f}')

    # Posterior의 평균과 신뢰구간
    post_mean = alpha_post / beta_post
    post_std = np.sqrt(alpha_post) / beta_post

    ax.axvline(post_mean, color=scenario["color"], linestyle='-',
              linewidth=2, alpha=0.7, label=f'Posterior 평균: {post_mean:.2f}')

    # 제목과 레이블
    ax.set_title(f"{scenario['name']}\n" +
                f"Gamma(α={alpha_post:.1f}, β={beta_post:.1f})",
                fontsize=13, fontweight='bold')
    ax.set_xlabel('λ (시간당 방문자 수)')
    ax.set_ylabel('확률 밀도')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 15)

plt.tight_layout()
plt.savefig('poisson_gamma_bayesian_update.png', dpi=300, bbox_inches='tight')
plt.show()

# 수치적 요약 출력
print("=" * 70)
print("Poisson-Gamma Conjugate Prior: 베이지안 업데이트 요약")
print("=" * 70)

for scenario in scenarios:
    n = len(scenario["observations"])
    sum_x = sum(scenario["observations"])

    alpha_post = alpha_prior + sum_x
    beta_post = beta_prior + n

    post_mean = alpha_post / beta_post
    post_var = alpha_post / (beta_post ** 2)
    post_std = np.sqrt(post_var)

    # 95% 신뢰구간
    ci_lower = stats.gamma.ppf(0.025, a=alpha_post, scale=1/beta_post)
    ci_upper = stats.gamma.ppf(0.975, a=alpha_post, scale=1/beta_post)

    print(f"\n{scenario['name']}")
    print("-" * 70)
    if n > 0:
        print(f"  관측값: {scenario['observations']}")
        print(f"  관측 횟수 n = {n}, 총합 Σx = {sum_x}")
    print(f"  Posterior: Gamma(α={alpha_post:.1f}, β={beta_post:.1f})")
    print(f"  Posterior 평균: {post_mean:.3f}")
    print(f"  Posterior 표준편차: {post_std:.3f}")
    print(f"  95% 신뢰구간: [{ci_lower:.3f}, {ci_upper:.3f}]")
