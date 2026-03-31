from flask import Flask, render_template, request, jsonify
import numpy as np
from scipy import stats

app = Flask(__name__)

def calculate_binomial_stats(success_count, n_trials, confidence_level=0.95):
    """Clopper-Pearson 신뢰구간 계산"""
    p_hat = success_count / n_trials
    std_dev = np.sqrt(n_trials * p_hat * (1 - p_hat))
    
    alpha = 1 - confidence_level
    
    if success_count == 0:
        clopper_lower = 0
    else:
        clopper_lower = stats.beta.ppf(alpha/2, success_count, n_trials - success_count + 1)
    
    if success_count == n_trials:
        clopper_upper = 1
    else:
        clopper_upper = stats.beta.ppf(1 - alpha/2, success_count + 1, n_trials - success_count)
    
    return {
        'success_count': success_count,
        'n_trials': n_trials,
        'success_rate': p_hat,
        'std_dev': std_dev,
        'clopper_pearson_ci': (clopper_lower, clopper_upper)
    }

def two_proportion_z_test(x_success, y_success, n_trials):
    """두 비율 차이 Z-검정 (X > Y)"""
    p_x = x_success / n_trials
    p_y = y_success / n_trials
    
    p_pool = (x_success + y_success) / (2 * n_trials)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1/n_trials + 1/n_trials))
    
    z_stat = (p_x - p_y) / se_pool
    p_value = 1 - stats.norm.cdf(z_stat)
    
    return {
        'z_statistic': z_stat,
        'p_value': p_value,
        'significant_05': p_value < 0.05,
        'significant_01': p_value < 0.01
    }

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/calculate', methods=['POST'])
def calculate():
    data = request.json
    x_success = int(data['x_success'])
    y_success = int(data['y_success'])
    n_trials = int(data['n_trials'])
    
    results_x = calculate_binomial_stats(x_success, n_trials)
    results_y = calculate_binomial_stats(y_success, n_trials)
    test_results = two_proportion_z_test(x_success, y_success, n_trials)
    
    return jsonify({
        'x': {
            'success_count': int(results_x['success_count']),
            'n_trials': int(results_x['n_trials']),
            'success_rate': float(results_x['success_rate'] * 100),
            'ci_lower': float(results_x['clopper_pearson_ci'][0] * 100),
            'ci_upper': float(results_x['clopper_pearson_ci'][1] * 100),
            'std_dev': float(results_x['std_dev'])
        },
        'y': {
            'success_count': int(results_y['success_count']),
            'n_trials': int(results_y['n_trials']),
            'success_rate': float(results_y['success_rate'] * 100),
            'ci_lower': float(results_y['clopper_pearson_ci'][0] * 100),
            'ci_upper': float(results_y['clopper_pearson_ci'][1] * 100),
            'std_dev': float(results_y['std_dev'])
        },
        'test': {
            'z_statistic': float(test_results['z_statistic']),
            'p_value': float(test_results['p_value']),
            'significant': bool(test_results['significant_05'])
        }
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
