import os
import sys
import numpy as np
import pandas as pd

import dash
from dash import dcc, html, Input, Output, State, dash_table
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.backtest.engine import BacktestEngine
from src.backtest.strategies import (
    FixedWeightDCA,
    TargetWeightRebalance,
    MovingAverageTiming,
    RiskParity,
)
from src.analysis.metrics import (
    calculate_metrics,
    calculate_drawdowns,
    contribution_decomposition,
    compare_strategies,
)
from src.analysis.rolling import (
    rolling_return,
    rolling_drawdown,
    rolling_volatility,
    rolling_sharpe,
)
from src.analysis.sensitivity import (
    parameter_sensitivity,
    two_dim_sensitivity,
    rebalance_threshold_sensitivity,
    ma_period_sensitivity,
    risk_parity_lookback_sensitivity,
)


DATA_PATH = os.path.join(os.path.dirname(__file__), 'data', 'prices.csv')

COLORS = {
    'gold': '#FFD700',
    'silver': '#C0C0C0',
    'bond': '#1E90FF',
    'cash': '#32CD32',
}

STRATEGY_COLORS = {
    '固定权重定投': '#FF6B6B',
    '目标权重再平衡': '#4ECDC4',
    '均线择时': '#45B7D1',
    '风险平价': '#96CEB4',
}


def load_prices(filepath=None):
    if filepath is None:
        filepath = DATA_PATH
    df = pd.read_csv(filepath, index_col=0, parse_dates=True)
    return df


app = dash.Dash(__name__)
server = app.server


def calculate_all_strategies(prices, weights, initial_cash, monthly_contribution,
                             rebalance_threshold, ma_period, risk_parity_lookback,
                             start_date, end_date):
    prices_filtered = prices.loc[start_date:end_date].copy()

    engine_kwargs = {
        'initial_cash': initial_cash,
        'monthly_contribution': monthly_contribution,
        'transaction_cost_rate': 0.001,
    }

    strategies = {
        '固定权重定投': FixedWeightDCA(weights=weights),
        '目标权重再平衡': TargetWeightRebalance(
            weights=weights,
            rebalance_threshold=rebalance_threshold,
        ),
        '均线择时': MovingAverageTiming(
            weights=weights,
            ma_period=ma_period,
            risk_asset='gold',
            safe_asset='bond',
        ),
        '风险平价': RiskParity(
            lookback_period=risk_parity_lookback,
        ),
    }

    results = {}
    for name, strategy in strategies.items():
        engine = BacktestEngine(prices_filtered, **engine_kwargs)
        result = engine.run(strategy)
        results[name] = result

    return results


app.layout = html.Div([
    html.H1('黄金白银债券组合回测工具', style={'textAlign': 'center', 'marginBottom': '20px'}),

    html.Div([
        html.Div([
            html.H3('基础设置', style={'marginTop': '0'}),
            html.Label('初始资金:'),
            dcc.Input(id='initial-cash', value=10000, type='number', min=1000, step=1000,
                      style={'width': '100%', 'marginBottom': '10px'}),

            html.Label('每月定投金额:'),
            dcc.Input(id='monthly-contribution', value=2000, type='number', min=0, step=500,
                      style={'width': '100%', 'marginBottom': '10px'}),

            html.Label('回测开始日期:'),
            dcc.Dropdown(id='start-date', style={'marginBottom': '10px'}),

            html.Label('回测结束日期:'),
            dcc.Dropdown(id='end-date', style={'marginBottom': '10px'}),
        ], style={'width': '23%', 'display': 'inline-block', 'verticalAlign': 'top',
                  'padding': '10px', 'backgroundColor': '#f5f5f5', 'borderRadius': '5px',
                  'marginRight': '1%'}),

        html.Div([
            html.H3('资产权重', style={'marginTop': '0'}),
            html.Label('黄金权重:'),
            dcc.Slider(id='gold-weight', min=0, max=1, step=0.05, value=0.3,
                       marks={0: '0%', 0.5: '50%', 1: '100%'},
                       tooltip={"placement": "bottom", "always_visible": True}),

            html.Label('白银权重:'),
            dcc.Slider(id='silver-weight', min=0, max=1, step=0.05, value=0.2,
                       marks={0: '0%', 0.5: '50%', 1: '100%'},
                       tooltip={"placement": "bottom", "always_visible": True}),

            html.Label('债券权重:'),
            dcc.Slider(id='bond-weight', min=0, max=1, step=0.05, value=0.35,
                       marks={0: '0%', 0.5: '50%', 1: '100%'},
                       tooltip={"placement": "bottom", "always_visible": True}),

            html.Label('现金权重:'),
            dcc.Slider(id='cash-weight', min=0, max=1, step=0.05, value=0.15,
                       marks={0: '0%', 0.5: '50%', 1: '100%'},
                       tooltip={"placement": "bottom", "always_visible": True}),

            html.Div(id='weight-sum', style={'marginTop': '10px', 'fontWeight': 'bold'}),
        ], style={'width': '23%', 'display': 'inline-block', 'verticalAlign': 'top',
                  'padding': '10px', 'backgroundColor': '#f5f5f5', 'borderRadius': '5px',
                  'marginRight': '1%'}),

        html.Div([
            html.H3('策略参数', style={'marginTop': '0'}),
            html.Label('再平衡阈值:'),
            dcc.Slider(id='rebalance-threshold', min=0.01, max=0.3, step=0.01, value=0.05,
                       marks={0.01: '1%', 0.1: '10%', 0.3: '30%'},
                       tooltip={"placement": "bottom", "always_visible": True}),

            html.Label('均线周期(天):'),
            dcc.Slider(id='ma-period', min=10, max=250, step=5, value=120,
                       marks={20: '20', 60: '60', 120: '120', 200: '200', 250: '250'},
                       tooltip={"placement": "bottom", "always_visible": True}),

            html.Label('风险平价回看期(天):'),
            dcc.Slider(id='risk-parity-lookback', min=10, max=250, step=5, value=60,
                       marks={20: '20', 60: '60', 120: '120', 200: '200'},
                       tooltip={"placement": "bottom", "always_visible": True}),

            html.Label('敏感性分析参数:'),
            dcc.Dropdown(
                id='sensitivity-param',
                options=[
                    {'label': '再平衡阈值', 'value': 'rebalance_threshold'},
                    {'label': '均线周期', 'value': 'ma_period'},
                    {'label': '风险平价回看期', 'value': 'lookback_period'},
                ],
                value='rebalance_threshold',
                style={'marginBottom': '10px'}
            ),
        ], style={'width': '23%', 'display': 'inline-block', 'verticalAlign': 'top',
                  'padding': '10px', 'backgroundColor': '#f5f5f5', 'borderRadius': '5px',
                  'marginRight': '1%'}),

        html.Div([
            html.H3('显示选项', style={'marginTop': '0'}),
            html.Label('净值归一化:'),
            dcc.Checklist(
                id='normalize-nav',
                options=[{'label': '启用', 'value': 'normalize'}],
                value=['normalize'],
                style={'marginBottom': '10px'}
            ),

            html.Label('显示回撤区间:'),
            dcc.Checklist(
                id='show-drawdown',
                options=[{'label': '显示', 'value': 'show'}],
                value=['show'],
                style={'marginBottom': '10px'}
            ),

            html.Label('滚动窗口(天):'),
            dcc.Slider(id='rolling-window', min=60, max=500, step=10, value=252,
                       marks={60: '60', 120: '120', 252: '252', 500: '500'},
                       tooltip={"placement": "bottom", "always_visible": True}),
        ], style={'width': '23%', 'display': 'inline-block', 'verticalAlign': 'top',
                  'padding': '10px', 'backgroundColor': '#f5f5f5', 'borderRadius': '5px'}),
    ], style={'marginBottom': '20px'}),

    html.Hr(),

    html.Div([
        html.H3('策略净值曲线对比'),
        dcc.Graph(id='nav-chart', style={'height': '400px'}),
    ], style={'marginBottom': '20px'}),

    html.Hr(),

    html.Div([
        html.H3('策略指标对比'),
        dash_table.DataTable(
            id='metrics-table',
            style_table={'overflowX': 'auto'},
            style_cell={'textAlign': 'center', 'padding': '8px'},
            style_header={'backgroundColor': 'lightgrey', 'fontWeight': 'bold'},
        ),
    ], style={'marginBottom': '20px'}),

    html.Hr(),

    html.Div([
        html.H3('回撤分析'),
        dcc.Graph(id='drawdown-chart', style={'height': '400px'}),
    ], style={'marginBottom': '20px'}),

    html.Hr(),

    html.Div([
        html.Div([
            html.H3('权重漂移 (选择策略)'),
            dcc.Dropdown(id='weight-strategy-select',
                         options=[{'label': s, 'value': s} for s in STRATEGY_COLORS.keys()],
                         value='目标权重再平衡',
                         style={'marginBottom': '10px'}),
            dcc.Graph(id='weight-area-chart', style={'height': '350px'}),
        ], style={'width': '49%', 'display': 'inline-block', 'verticalAlign': 'top',
                  'marginRight': '1%'}),

        html.Div([
            html.H3('资产收益贡献分解'),
            dcc.Dropdown(id='contrib-strategy-select',
                         options=[{'label': s, 'value': s} for s in STRATEGY_COLORS.keys()],
                         value='固定权重定投',
                         style={'marginBottom': '10px'}),
            dcc.Graph(id='contribution-chart', style={'height': '350px'}),
        ], style={'width': '49%', 'display': 'inline-block', 'verticalAlign': 'top'}),
    ], style={'marginBottom': '20px'}),

    html.Hr(),

    html.Div([
        html.H3('滚动分析 (一年滚动收益和回撤)'),
        dcc.Dropdown(id='rolling-strategy-select',
                     options=[{'label': s, 'value': s} for s in STRATEGY_COLORS.keys()],
                     value='固定权重定投',
                     style={'width': '30%', 'marginBottom': '10px'}),
        dcc.Graph(id='rolling-chart', style={'height': '400px'}),
    ], style={'marginBottom': '20px'}),

    html.Hr(),

    html.Div([
        html.H3('参数敏感性分析'),
        dcc.Graph(id='sensitivity-chart', style={'height': '450px'}),
    ], style={'marginBottom': '20px'}),

    dcc.Store(id='prices-store'),
])


@app.callback(
    Output('start-date', 'options'),
    Output('end-date', 'options'),
    Output('start-date', 'value'),
    Output('end-date', 'value'),
    Input('initial-cash', 'value'),
)
def update_date_options(_):
    prices = load_prices()
    dates = prices.index.strftime('%Y-%m-%d').tolist()
    options = [{'label': d, 'value': d} for d in dates]
    return options, options, dates[0], dates[-1]


@app.callback(
    Output('weight-sum', 'children'),
    Input('gold-weight', 'value'),
    Input('silver-weight', 'value'),
    Input('bond-weight', 'value'),
    Input('cash-weight', 'value'),
)
def update_weight_sum(gold, silver, bond, cash):
    total = gold + silver + bond + cash
    color = 'green' if abs(total - 1.0) < 0.01 else 'red'
    return html.Div(f'权重合计: {total:.1%}', style={'color': color})


@app.callback(
    Output('nav-chart', 'figure'),
    Output('metrics-table', 'data'),
    Output('metrics-table', 'columns'),
    Output('drawdown-chart', 'figure'),
    Output('weight-area-chart', 'figure'),
    Output('contribution-chart', 'figure'),
    Output('rolling-chart', 'figure'),
    Output('sensitivity-chart', 'figure'),
    Input('initial-cash', 'value'),
    Input('monthly-contribution', 'value'),
    Input('start-date', 'value'),
    Input('end-date', 'value'),
    Input('gold-weight', 'value'),
    Input('silver-weight', 'value'),
    Input('bond-weight', 'value'),
    Input('cash-weight', 'value'),
    Input('rebalance-threshold', 'value'),
    Input('ma-period', 'value'),
    Input('risk-parity-lookback', 'value'),
    Input('sensitivity-param', 'value'),
    Input('normalize-nav', 'value'),
    Input('show-drawdown', 'value'),
    Input('rolling-window', 'value'),
    Input('weight-strategy-select', 'value'),
    Input('contrib-strategy-select', 'value'),
    Input('rolling-strategy-select', 'value'),
)
def update_all_charts(
    initial_cash, monthly_contribution, start_date, end_date,
    gold_w, silver_w, bond_w, cash_w,
    rebalance_threshold, ma_period, risk_parity_lookback,
    sensitivity_param,
    normalize_nav, show_drawdown, rolling_window,
    weight_strategy, contrib_strategy, rolling_strategy
):
    if not start_date or not end_date:
        return go.Figure(), [], [], go.Figure(), go.Figure(), go.Figure(), go.Figure(), go.Figure()

    prices = load_prices()

    weights = {
        'gold': gold_w,
        'silver': silver_w,
        'bond': bond_w,
        'cash': cash_w,
    }

    total_weight = sum(weights.values())
    if abs(total_weight - 1.0) > 1e-6:
        factor = 1.0 / total_weight if total_weight > 0 else 1.0
        weights = {k: v * factor for k, v in weights.items()}

    try:
        results = calculate_all_strategies(
            prices, weights,
            initial_cash=initial_cash if initial_cash else 10000,
            monthly_contribution=monthly_contribution if monthly_contribution else 0,
            rebalance_threshold=rebalance_threshold,
            ma_period=ma_period,
            risk_parity_lookback=risk_parity_lookback,
            start_date=start_date,
            end_date=end_date,
        )
    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(text=f'错误: {str(e)}', xref='paper', yref='paper',
                           x=0.5, y=0.5, showarrow=False)
        return fig, [], [], fig, fig, fig, fig, fig

    normalize = 'normalize' in normalize_nav
    show_dd = 'show' in show_drawdown

    nav_fig = create_nav_chart(results, normalize)
    metrics_data, metrics_columns = create_metrics_table(results)
    drawdown_fig = create_drawdown_chart(results, show_dd)
    weight_fig = create_weight_area_chart(results, weight_strategy)
    contrib_fig = create_contribution_chart(results, contrib_strategy)
    rolling_fig = create_rolling_chart(results, rolling_strategy, rolling_window)
    sensitivity_fig = create_sensitivity_chart(
        prices, weights, sensitivity_param,
        rebalance_threshold, ma_period, risk_parity_lookback,
        start_date, end_date, initial_cash, monthly_contribution
    )

    return (nav_fig, metrics_data, metrics_columns,
            drawdown_fig, weight_fig, contrib_fig, rolling_fig, sensitivity_fig)


def create_nav_chart(results, normalize=True):
    fig = go.Figure()

    for name, result in results.items():
        nav = result.unit_nav.copy()
        if normalize:
            nav = nav / nav.iloc[0]

        fig.add_trace(go.Scatter(
            x=nav.index,
            y=nav.values,
            mode='lines',
            name=name,
            line=dict(color=STRATEGY_COLORS.get(name, None), width=2),
        ))

    fig.update_layout(
        title='策略净值曲线 (单位净值)',
        xaxis_title='日期',
        yaxis_title='归一化单位净值' if normalize else '单位净值',
        hovermode='x unified',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
        margin=dict(l=50, r=50, t=50, b=50),
    )

    return fig


def create_metrics_table(results):
    all_metrics = []
    for name, result in results.items():
        m = calculate_metrics(
            result.nav,
            unit_nav=result.unit_nav,
            total_invested=result.total_invested,
        )
        m['策略'] = name
        m['交易成本'] = result.transaction_costs
        all_metrics.append(m)

    df = pd.DataFrame(all_metrics)
    df = df.set_index('策略')

    display_metrics = [
        '总收益率', '年化收益', '年化波动', '夏普比率',
        '最大回撤', '卡玛比率', '日胜率', '盈亏比',
        '总投入', '最终资产', '总盈利', '成本收益率', '交易成本',
    ]

    df_display = df[display_metrics].copy()

    format_map = {
        '总收益率': '{:.2%}',
        '年化收益': '{:.2%}',
        '年化波动': '{:.2%}',
        '夏普比率': '{:.3f}',
        '最大回撤': '{:.2%}',
        '卡玛比率': '{:.3f}',
        '日胜率': '{:.2%}',
        '盈亏比': '{:.3f}',
        '总投入': '¥{:,.0f}',
        '最终资产': '¥{:,.0f}',
        '总盈利': '¥{:,.0f}',
        '成本收益率': '{:.2%}',
        '交易成本': '¥{:,.2f}',
    }

    data = []
    for metric in display_metrics:
        row = {'指标': metric}
        for strategy in df_display.index:
            val = df_display.loc[strategy, metric]
            if metric in format_map:
                row[strategy] = format_map[metric].format(val)
            else:
                row[strategy] = f'{val:.4f}'
        data.append(row)

    columns = [{'name': '指标', 'id': '指标'}]
    for strategy in df_display.index:
        columns.append({'name': strategy, 'id': strategy})

    return data, columns


def create_drawdown_chart(results, show_periods=True):
    fig = go.Figure()

    for name, result in results.items():
        nav = result.unit_nav
        peak = nav.expanding().max()
        drawdown = nav / peak - 1

        fig.add_trace(go.Scatter(
            x=drawdown.index,
            y=drawdown.values,
            mode='lines',
            name=name,
            line=dict(color=STRATEGY_COLORS.get(name, None), width=1.5),
            fill='tozeroy',
            opacity=0.3,
        ))

    fig.update_layout(
        title='回撤曲线 (基于单位净值)',
        xaxis_title='日期',
        yaxis_title='回撤幅度',
        yaxis_tickformat='.1%',
        hovermode='x unified',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
        margin=dict(l=50, r=50, t=50, b=50),
    )

    return fig


def create_weight_area_chart(results, strategy_name):
    if strategy_name not in results:
        return go.Figure()

    result = results[strategy_name]
    weights = result.weights

    fig = go.Figure()

    for asset in weights.columns:
        fig.add_trace(go.Scatter(
            x=weights.index,
            y=weights[asset].values,
            mode='lines',
            name=asset,
            stackgroup='one',
            line=dict(width=0.5),
            fillcolor=COLORS.get(asset, None),
        ))

    fig.update_layout(
        title=f'{strategy_name} - 资产权重变化',
        xaxis_title='日期',
        yaxis_title='权重',
        yaxis_tickformat='.0%',
        hovermode='x unified',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
        margin=dict(l=50, r=50, t=50, b=50),
    )

    return fig


def create_contribution_chart(results, strategy_name):
    if strategy_name not in results:
        return go.Figure()

    result = results[strategy_name]
    contrib = contribution_decomposition(result.positions, result.prices, result.weights)

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=contrib.index,
        y=contrib['收益贡献占比'],
        text=[f'{v:.1%}' for v in contrib['收益贡献占比']],
        textposition='auto',
        marker_color=[COLORS.get(a, 'blue') for a in contrib.index],
    ))

    fig.update_layout(
        title=f'{strategy_name} - 资产收益贡献占比',
        xaxis_title='资产',
        yaxis_title='收益贡献占比',
        yaxis_tickformat='.0%',
        margin=dict(l=50, r=50, t=50, b=50),
        showlegend=False,
    )

    return fig


def create_rolling_chart(results, strategy_name, window=252):
    if strategy_name not in results:
        return go.Figure()

    result = results[strategy_name]
    nav = result.unit_nav

    if len(nav) < window:
        fig = go.Figure()
        fig.add_annotation(
            text=f'数据不足，需要至少 {window} 天',
            xref='paper', yref='paper', x=0.5, y=0.5, showarrow=False
        )
        return fig

    roll_ret = rolling_return(nav, window=window)
    roll_dd = rolling_drawdown(nav, window=window)

    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('滚动一年收益率', '滚动一年最大回撤'),
        shared_xaxes=True,
        vertical_spacing=0.08,
    )

    fig.add_trace(go.Scatter(
        x=roll_ret.index,
        y=roll_ret.values,
        mode='lines',
        name='滚动收益',
        line=dict(color=STRATEGY_COLORS.get(strategy_name, 'blue'), width=2),
        fill='tozeroy',
        opacity=0.3,
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=roll_dd.index,
        y=roll_dd.values,
        mode='lines',
        name='滚动回撤',
        line=dict(color='red', width=2),
        fill='tozeroy',
        opacity=0.3,
    ), row=2, col=1)

    fig.update_yaxes(tickformat='.1%', row=1, col=1)
    fig.update_yaxes(tickformat='.1%', row=2, col=1)

    fig.update_layout(
        title=f'{strategy_name} - 滚动分析 (窗口={window}天)',
        height=500,
        margin=dict(l=50, r=50, t=80, b=50),
        showlegend=False,
    )

    return fig


def create_sensitivity_chart(prices, weights, param_name,
                             rebalance_threshold, ma_period, risk_parity_lookback,
                             start_date, end_date, initial_cash, monthly_contribution):
    prices_filtered = prices.loc[start_date:end_date].copy()

    engine_kwargs = {
        'initial_cash': initial_cash if initial_cash else 10000,
        'monthly_contribution': monthly_contribution if monthly_contribution else 0,
        'transaction_cost_rate': 0.001,
    }

    metrics_list = ['年化收益', '年化波动', '夏普比率', '最大回撤', '卡玛比率']

    if param_name == 'rebalance_threshold':
        strategy_class = TargetWeightRebalance
        param_values = [0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2]
        base_params = {'weights': weights}
        x_label = '再平衡阈值'
    elif param_name == 'ma_period':
        strategy_class = MovingAverageTiming
        param_values = [20, 30, 50, 60, 80, 100, 120, 150, 200, 250]
        base_params = {'weights': weights, 'risk_asset': 'gold', 'safe_asset': 'bond'}
        x_label = '均线周期(天)'
    elif param_name == 'lookback_period':
        strategy_class = RiskParity
        param_values = [10, 20, 30, 60, 90, 120, 180, 252]
        base_params = {}
        x_label = '风险平价回看期(天)'
    else:
        return go.Figure()

    results_data = {m: [] for m in metrics_list}

    for value in param_values:
        params = base_params.copy()
        params[param_name] = value
        strategy = strategy_class(**params)
        engine = BacktestEngine(prices_filtered, **engine_kwargs)
        result = engine.run(strategy)
        metrics = calculate_metrics(result.nav, unit_nav=result.unit_nav)
        for m in metrics_list:
            results_data[m].append(metrics.get(m, 0))

    fig = go.Figure()

    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']

    for i, metric in enumerate(metrics_list):
        fig.add_trace(go.Scatter(
            x=param_values,
            y=results_data[metric],
            mode='lines+markers',
            name=metric,
            yaxis='y' if metric != '最大回撤' else 'y2',
            line=dict(color=colors[i % len(colors)], width=2),
        ))

    fig.update_layout(
        title=f'参数敏感性分析 - {x_label}',
        xaxis_title=x_label,
        yaxis_title='收益/比率',
        yaxis2=dict(
            title='回撤',
            overlaying='y',
            side='right',
            tickformat='.1%',
        ),
        hovermode='x unified',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
        margin=dict(l=50, r=50, t=50, b=50),
    )

    return fig


if __name__ == '__main__':
    app.run_server(debug=True, port=8166, host='0.0.0.0')
