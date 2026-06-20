import os
import sys
import io
import base64
import numpy as np
import pandas as pd

import dash
from dash import dcc, html, Input, Output, State, dash_table, callback
from dash.exceptions import PreventUpdate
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

GLOBAL_PRICES = None


def load_prices(filepath=None):
    global GLOBAL_PRICES
    if filepath is None:
        filepath = DATA_PATH
    df = pd.read_csv(filepath, index_col=0, parse_dates=True)
    GLOBAL_PRICES = df
    return df


def get_prices():
    global GLOBAL_PRICES
    if GLOBAL_PRICES is None:
        return load_prices()
    return GLOBAL_PRICES


def parse_csv_contents(contents, filename):
    if contents is None:
        return None
    try:
        content_type, content_string = contents.split(',')
        decoded = base64.b64decode(content_string)
        if 'csv' in filename:
            df = pd.read_csv(io.StringIO(decoded.decode('utf-8-sig')), index_col=0, parse_dates=True)
            return df
    except Exception as e:
        print(f"Error parsing CSV: {e}")
        return None


app = dash.Dash(__name__, suppress_callback_exceptions=True)
server = app.server


initial_prices = load_prices()
initial_dates = initial_prices.index.strftime('%Y-%m-%d').tolist()


app.layout = html.Div([
    html.H1('黄金白银债券组合回测工具', style={'textAlign': 'center', 'marginBottom': '20px'}),

    html.Div([
        html.Div([
            html.H4('数据导入', style={'marginTop': '0'}),
            dcc.Upload(
                id='upload-data',
                children=html.Div([
                    '拖拽CSV文件到这里 ',
                    html.A('或点击选择文件')
                ]),
                style={
                    'width': '100%',
                    'height': '60px',
                    'lineHeight': '60px',
                    'borderWidth': '1px',
                    'borderStyle': 'dashed',
                    'borderRadius': '5px',
                    'textAlign': 'center',
                    'margin': '5px 0 10px 0',
                    'backgroundColor': '#fafafa'
                },
                multiple=False
            ),
            html.Div(id='upload-status', style={'fontSize': '12px', 'marginBottom': '10px'}),

            html.Label('初始资金:'),
            dcc.Input(id='initial-cash', value=10000, type='number', min=1000, step=1000,
                      style={'width': '100%', 'marginBottom': '10px'}),

            html.Label('每月定投金额:'),
            dcc.Input(id='monthly-contribution', value=2000, type='number', min=0, step=500,
                      style={'width': '100%', 'marginBottom': '10px'}),

            html.Label('回测开始日期:'),
            dcc.Dropdown(id='start-date',
                         options=[{'label': d, 'value': d} for d in initial_dates],
                         value=initial_dates[0],
                         style={'marginBottom': '10px'}),

            html.Label('回测结束日期:'),
            dcc.Dropdown(id='end-date',
                         options=[{'label': d, 'value': d} for d in initial_dates],
                         value=initial_dates[-1],
                         style={'marginBottom': '10px'}),
        ], style={'width': '23%', 'display': 'inline-block', 'verticalAlign': 'top',
                  'padding': '10px', 'backgroundColor': '#f5f5f5', 'borderRadius': '5px',
                  'marginRight': '1%'}),

        html.Div([
            html.H4('资产权重', style={'marginTop': '0'}),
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
            html.H4('策略参数', style={'marginTop': '0'}),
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

            html.Label('热力图指标:'),
            dcc.Dropdown(
                id='heatmap-metric',
                options=[
                    {'label': '年化收益', 'value': '年化收益'},
                    {'label': '夏普比率', 'value': '夏普比率'},
                    {'label': '最大回撤', 'value': '最大回撤'},
                    {'label': '卡玛比率', 'value': '卡玛比率'},
                ],
                value='夏普比率',
                style={'marginBottom': '10px'}
            ),

            html.Label('热力图策略:'),
            dcc.Dropdown(
                id='heatmap-strategy',
                options=[
                    {'label': '目标权重再平衡', 'value': 'rebalance'},
                    {'label': '均线择时', 'value': 'ma_timing'},
                    {'label': '风险平价', 'value': 'risk_parity'},
                ],
                value='rebalance',
                style={'marginBottom': '10px'}
            ),
        ], style={'width': '23%', 'display': 'inline-block', 'verticalAlign': 'top',
                  'padding': '10px', 'backgroundColor': '#f5f5f5', 'borderRadius': '5px',
                  'marginRight': '1%'}),

        html.Div([
            html.H4('显示选项', style={'marginTop': '0'}),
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

            html.Label('选择单策略分析:'),
            dcc.Dropdown(
                id='single-strategy-select',
                options=[{'label': s, 'value': s} for s in STRATEGY_COLORS.keys()],
                value='目标权重再平衡',
                style={'marginBottom': '10px'}
            ),
        ], style={'width': '23%', 'display': 'inline-block', 'verticalAlign': 'top',
                  'padding': '10px', 'backgroundColor': '#f5f5f5', 'borderRadius': '5px'}),
    ], style={'marginBottom': '20px'}),

    html.Hr(),

    html.Div([
        html.H3('策略净值曲线对比'),
        dcc.Loading(
            id='loading-nav',
            type='default',
            children=[dcc.Graph(id='nav-chart', style={'height': '400px'})],
        ),
    ], style={'marginBottom': '20px'}),

    html.Hr(),

    html.Div([
        html.H3('策略指标对比'),
        dcc.Loading(
            id='loading-metrics',
            type='default',
            children=[
                dash_table.DataTable(
                    id='metrics-table',
                    style_table={'overflowX': 'auto'},
                    style_cell={'textAlign': 'center', 'padding': '8px'},
                    style_header={'backgroundColor': 'lightgrey', 'fontWeight': 'bold'},
                )
            ],
        ),
    ], style={'marginBottom': '20px'}),

    html.Hr(),

    html.Div([
        html.H3('回撤分析'),
        dcc.Loading(
            id='loading-dd',
            type='default',
            children=[dcc.Graph(id='drawdown-chart', style={'height': '400px'})],
        ),
    ], style={'marginBottom': '20px'}),

    html.Hr(),

    html.Div([
        html.Div([
            html.H3('权重漂移堆叠面积图'),
            dcc.Graph(id='weight-area-chart', style={'height': '350px'}),
        ], style={'width': '49%', 'display': 'inline-block', 'verticalAlign': 'top',
                  'marginRight': '1%'}),

        html.Div([
            html.H3('资产收益贡献分解'),
            dcc.Graph(id='contribution-chart', style={'height': '350px'}),
        ], style={'width': '49%', 'display': 'inline-block', 'verticalAlign': 'top'}),
    ], style={'marginBottom': '20px'}),

    html.Hr(),

    html.Div([
        html.H3('滚动分析 (一年滚动收益和回撤)'),
        dcc.Graph(id='rolling-chart', style={'height': '400px'}),
    ], style={'marginBottom': '20px'}),

    html.Hr(),

    html.Div([
        html.H3('参数敏感性分析热力图'),
        html.Div([
            html.Div([
                html.Label('参数1 (Y轴):'),
                dcc.Dropdown(id='heatmap-param1', style={'marginBottom': '10px'}),
            ], style={'width': '30%', 'display': 'inline-block', 'marginRight': '3%'}),
            html.Div([
                html.Label('参数2 (X轴):'),
                dcc.Dropdown(id='heatmap-param2', style={'marginBottom': '10px'}),
            ], style={'width': '30%', 'display': 'inline-block', 'marginRight': '3%'}),
            html.Div([
                html.Label(' '),
                html.Button('计算热力图', id='calc-heatmap-btn', n_clicks=0,
                           style={'width': '100%', 'padding': '10px', 'backgroundColor': '#007bff',
                                  'color': 'white', 'border': 'none', 'borderRadius': '5px',
                                  'cursor': 'pointer'}),
            ], style={'width': '30%', 'display': 'inline-block', 'verticalAlign': 'top'}),
        ]),
        dcc.Loading(
            id='loading-heatmap',
            type='default',
            children=[dcc.Graph(id='sensitivity-heatmap', style={'height': '500px'})],
        ),
    ], style={'marginBottom': '20px'}),

    dcc.Store(id='backtest-results-store'),
    dcc.Store(id='prices-store'),
])


@callback(
    Output('prices-store', 'data'),
    Output('upload-status', 'children'),
    Output('start-date', 'options'),
    Output('end-date', 'options'),
    Output('start-date', 'value'),
    Output('end-date', 'value'),
    Input('upload-data', 'contents'),
    State('upload-data', 'filename'),
    prevent_initial_call=False,
)
def handle_upload(contents, filename):
    ctx = dash.callback_context
    if not ctx.triggered or contents is None:
        prices = load_prices()
        dates = prices.index.strftime('%Y-%m-%d').tolist()
        options = [{'label': d, 'value': d} for d in dates]
        return None, f'使用默认数据: {len(prices)} 天', options, options, dates[0], dates[-1]

    df = parse_csv_contents(contents, filename)
    if df is None:
        prices = load_prices()
        dates = prices.index.strftime('%Y-%m-%d').tolist()
        options = [{'label': d, 'value': d} for d in dates]
        return None, '文件解析失败，使用默认数据', options, options, dates[0], dates[-1]

    required_cols = ['gold', 'silver', 'bond', 'cash']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        prices = load_prices()
        dates = prices.index.strftime('%Y-%m-%d').tolist()
        options = [{'label': d, 'value': d} for d in dates]
        return None, f'缺少列: {missing}，使用默认数据', options, options, dates[0], dates[-1]

    global GLOBAL_PRICES
    GLOBAL_PRICES = df
    dates = df.index.strftime('%Y-%m-%d').tolist()
    options = [{'label': d, 'value': d} for d in dates]
    return df.to_json(date_format='iso'), f'已加载 {filename}: {len(df)} 天', options, options, dates[0], dates[-1]


@callback(
    Output('weight-sum', 'children'),
    Input('gold-weight', 'value'),
    Input('silver-weight', 'value'),
    Input('bond-weight', 'value'),
    Input('cash-weight', 'value'),
)
def update_weight_sum(gold, silver, bond, cash):
    if None in [gold, silver, bond, cash]:
        return html.Div('请设置所有权重', style={'color': 'orange'})
    total = gold + silver + bond + cash
    color = 'green' if abs(total - 1.0) < 0.01 else 'red'
    return html.Div(f'权重合计: {total:.1%}', style={'color': color})


def run_all_backtests(prices, start_date, end_date, weights, initial_cash, monthly_contribution,
                      rebalance_threshold, ma_period, risk_parity_lookback):
    prices_filtered = prices.loc[start_date:end_date].copy()

    engine_kwargs = {
        'initial_cash': initial_cash if initial_cash else 10000,
        'monthly_contribution': monthly_contribution if monthly_contribution else 0,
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
        try:
            engine = BacktestEngine(prices_filtered, **engine_kwargs)
            result = engine.run(strategy)
            results[name] = result
        except Exception as e:
            print(f"Error running {name}: {e}")

    return results


@callback(
    Output('backtest-results-store', 'data'),
    Input('start-date', 'value'),
    Input('end-date', 'value'),
    Input('gold-weight', 'value'),
    Input('silver-weight', 'value'),
    Input('bond-weight', 'value'),
    Input('cash-weight', 'value'),
    Input('initial-cash', 'value'),
    Input('monthly-contribution', 'value'),
    Input('rebalance-threshold', 'value'),
    Input('ma-period', 'value'),
    Input('risk-parity-lookback', 'value'),
    State('prices-store', 'data'),
)
def update_backtest_results(start_date, end_date, gold_w, silver_w, bond_w, cash_w,
                            initial_cash, monthly_contribution, rebalance_threshold,
                            ma_period, risk_parity_lookback, prices_json):
    if None in [start_date, end_date, gold_w, silver_w, bond_w, cash_w]:
        raise PreventUpdate

    try:
        if prices_json:
            prices = pd.read_json(io.StringIO(prices_json), convert_dates=True)
            prices.index = pd.to_datetime(prices.index)
        else:
            prices = get_prices()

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

        results = run_all_backtests(
            prices, start_date, end_date, weights,
            initial_cash, monthly_contribution,
            rebalance_threshold, ma_period, risk_parity_lookback
        )

        summary = {}
        for name, result in results.items():
            weights_dict = {}
            for col in result.weights.columns:
                weights_dict[col] = result.weights[col].tolist()

            positions_dict = {}
            for col in result.positions.columns:
                positions_dict[col] = result.positions[col].tolist()

            prices_dict = {}
            for col in result.prices.columns:
                prices_dict[col] = result.prices[col].tolist()

            summary[name] = {
                'unit_nav': result.unit_nav.tolist(),
                'nav': result.nav.tolist(),
                'dates': result.nav.index.strftime('%Y-%m-%d').tolist(),
                'weights': weights_dict,
                'positions': positions_dict,
                'prices': prices_dict,
                'total_invested': result.total_invested,
                'transaction_costs': result.transaction_costs,
            }

        import json
        return json.dumps(summary)
    except Exception as e:
        print(f"Error in update_backtest_results: {e}")
        import traceback
        traceback.print_exc()
        raise PreventUpdate


@callback(
    Output('nav-chart', 'figure'),
    Input('backtest-results-store', 'data'),
    Input('normalize-nav', 'value'),
)
def update_nav_chart(results_json, normalize_nav):
    if not results_json:
        return go.Figure()

    import json
    results = json.loads(results_json)

    fig = go.Figure()
    normalize = 'normalize' in (normalize_nav or [])

    for name, data in results.items():
        nav = pd.Series(data['unit_nav'], index=pd.to_datetime(data['dates']))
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


@callback(
    Output('metrics-table', 'data'),
    Output('metrics-table', 'columns'),
    Input('backtest-results-store', 'data'),
)
def update_metrics_table(results_json):
    if not results_json:
        return [], [{'name': '指标', 'id': '指标'}]

    import json
    results = json.loads(results_json)

    all_metrics = []
    for name, data in results.items():
        unit_nav = pd.Series(data['unit_nav'], index=pd.to_datetime(data['dates']))
        nav = pd.Series(data['nav'], index=pd.to_datetime(data['dates']))
        m = calculate_metrics(nav, unit_nav=unit_nav, total_invested=data['total_invested'])
        m['策略'] = name
        m['交易成本'] = data['transaction_costs']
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


@callback(
    Output('drawdown-chart', 'figure'),
    Input('backtest-results-store', 'data'),
    Input('show-drawdown', 'value'),
)
def update_drawdown_chart(results_json, show_dd):
    if not results_json:
        return go.Figure()

    import json
    results = json.loads(results_json)

    fig = go.Figure()

    for name, data in results.items():
        nav = pd.Series(data['unit_nav'], index=pd.to_datetime(data['dates']))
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


@callback(
    Output('weight-area-chart', 'figure'),
    Input('backtest-results-store', 'data'),
    Input('single-strategy-select', 'value'),
)
def update_weight_chart(results_json, strategy_name):
    if not results_json or not strategy_name:
        return go.Figure()

    import json
    results = json.loads(results_json)

    if strategy_name not in results:
        return go.Figure()

    data = results[strategy_name]
    weights = pd.DataFrame(data['weights'], index=pd.to_datetime(data['dates']))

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


@callback(
    Output('contribution-chart', 'figure'),
    Input('backtest-results-store', 'data'),
    Input('single-strategy-select', 'value'),
)
def update_contribution_chart(results_json, strategy_name):
    if not results_json or not strategy_name:
        return go.Figure()

    import json
    results = json.loads(results_json)

    if strategy_name not in results:
        return go.Figure()

    data = results[strategy_name]
    positions = pd.DataFrame(data['positions'], index=pd.to_datetime(data['dates']))
    prices = pd.DataFrame(data['prices'], index=pd.to_datetime(data['dates']))
    weights = pd.DataFrame(data['weights'], index=pd.to_datetime(data['dates']))

    try:
        contrib = contribution_decomposition(positions, prices, weights)
    except:
        return go.Figure()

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


@callback(
    Output('rolling-chart', 'figure'),
    Input('backtest-results-store', 'data'),
    Input('single-strategy-select', 'value'),
    Input('rolling-window', 'value'),
)
def update_rolling_chart(results_json, strategy_name, window):
    if not results_json or not strategy_name:
        return go.Figure()

    import json
    results = json.loads(results_json)

    if strategy_name not in results:
        return go.Figure()

    data = results[strategy_name]
    nav = pd.Series(data['unit_nav'], index=pd.to_datetime(data['dates']))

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


@callback(
    Output('heatmap-param1', 'options'),
    Output('heatmap-param1', 'value'),
    Output('heatmap-param2', 'options'),
    Output('heatmap-param2', 'value'),
    Input('heatmap-strategy', 'value'),
)
def update_heatmap_params(heatmap_strategy):
    if heatmap_strategy == 'rebalance':
        params = [
            {'label': '再平衡阈值', 'value': 'rebalance_threshold'},
            {'label': '债券权重', 'value': 'bond_weight'},
        ]
        return params, 'rebalance_threshold', params, 'bond_weight'
    elif heatmap_strategy == 'ma_timing':
        params = [
            {'label': '均线周期', 'value': 'ma_period'},
            {'label': '风险资产', 'value': 'risk_asset'},
        ]
        return params, 'ma_period', params, 'risk_asset'
    elif heatmap_strategy == 'risk_parity':
        params = [
            {'label': '回看期', 'value': 'lookback_period'},
            {'label': '再平衡阈值', 'value': 'rebalance_threshold'},
        ]
        return params, 'lookback_period', params, 'rebalance_threshold'
    else:
        return [], None, [], None


def run_heatmap_sensitivity(prices, start_date, end_date, heatmap_strategy, metric_name,
                            param1_name, param2_name, base_weights,
                            initial_cash, monthly_contribution):
    prices_filtered = prices.loc[start_date:end_date].copy()

    engine_kwargs = {
        'initial_cash': initial_cash if initial_cash else 10000,
        'monthly_contribution': monthly_contribution if monthly_contribution else 0,
        'transaction_cost_rate': 0.001,
    }

    if heatmap_strategy == 'rebalance':
        strategy_class = TargetWeightRebalance
        p1_values = [0.03, 0.06, 0.10]
        p2_values = [0.25, 0.40, 0.55]
    elif heatmap_strategy == 'ma_timing':
        strategy_class = MovingAverageTiming
        p1_values = [50, 120, 200]
        p2_values = [0.2, 0.35, 0.5]
    elif heatmap_strategy == 'risk_parity':
        strategy_class = RiskParity
        p1_values = [20, 60, 120]
        p2_values = [0.02, 0.05, 0.08]
    else:
        return pd.DataFrame()

    results = pd.DataFrame(
        index=p1_values,
        columns=p2_values,
        dtype=float,
    )

    for p1 in p1_values:
        for p2 in p2_values:
            try:
                if heatmap_strategy == 'rebalance':
                    weights = base_weights.copy()
                    if param1_name == 'rebalance_threshold':
                        threshold = p1
                        if param2_name == 'bond_weight':
                            weights['bond'] = p2
                            remaining = 1 - p2
                            weights['gold'] = base_weights['gold'] / (base_weights['gold'] + base_weights['silver'] + base_weights['cash']) * remaining
                            weights['silver'] = base_weights['silver'] / (base_weights['gold'] + base_weights['silver'] + base_weights['cash']) * remaining
                            weights['cash'] = base_weights['cash'] / (base_weights['gold'] + base_weights['silver'] + base_weights['cash']) * remaining
                    strategy = strategy_class(weights=weights, rebalance_threshold=threshold)
                elif heatmap_strategy == 'ma_timing':
                    weights = base_weights.copy()
                    if param1_name == 'ma_period':
                        ma_p = p1
                    if param2_name == 'risk_asset':
                        weights['gold'] = p2
                        remaining = 1 - p2
                        weights['bond'] = base_weights['bond'] / (base_weights['bond'] + base_weights['silver'] + base_weights['cash']) * remaining
                        weights['silver'] = base_weights['silver'] / (base_weights['bond'] + base_weights['silver'] + base_weights['cash']) * remaining
                        weights['cash'] = base_weights['cash'] / (base_weights['bond'] + base_weights['silver'] + base_weights['cash']) * remaining
                    strategy = strategy_class(weights=weights, ma_period=ma_p, risk_asset='gold', safe_asset='bond')
                elif heatmap_strategy == 'risk_parity':
                    if param1_name == 'lookback_period':
                        lb = p1
                    if param2_name == 'rebalance_threshold':
                        pass
                    strategy = strategy_class(lookback_period=lb)

                engine = BacktestEngine(prices_filtered, **engine_kwargs)
                result = engine.run(strategy)
                metrics = calculate_metrics(result.nav, unit_nav=result.unit_nav)
                val = metrics.get(metric_name, 0)
                if metric_name == '最大回撤':
                    val = abs(val)
                results.loc[p1, p2] = val
            except Exception as e:
                print(f"Heatmap error at {p1}, {p2}: {e}")
                results.loc[p1, p2] = 0

    results.index.name = param1_name
    results.columns.name = param2_name
    return results


@callback(
    Output('sensitivity-heatmap', 'figure'),
    Input('calc-heatmap-btn', 'n_clicks'),
    State('heatmap-strategy', 'value'),
    State('heatmap-metric', 'value'),
    State('heatmap-param1', 'value'),
    State('heatmap-param2', 'value'),
    State('start-date', 'value'),
    State('end-date', 'value'),
    State('gold-weight', 'value'),
    State('silver-weight', 'value'),
    State('bond-weight', 'value'),
    State('cash-weight', 'value'),
    State('initial-cash', 'value'),
    State('monthly-contribution', 'value'),
    State('prices-store', 'data'),
    prevent_initial_call=True,
)
def update_sensitivity_heatmap(n_clicks, heatmap_strategy, metric_name,
                               param1_name, param2_name,
                               start_date, end_date, gold_w, silver_w, bond_w, cash_w,
                               initial_cash, monthly_contribution, prices_json):
    if n_clicks is None or n_clicks == 0:
        fig = go.Figure()
        fig.add_annotation(
            text='请选择参数后点击"计算热力图"按钮',
            xref='paper', yref='paper', x=0.5, y=0.5, showarrow=False,
            font=dict(size=14)
        )
        fig.update_layout(margin=dict(l=80, r=50, t=80, b=50))
        return fig

    if None in [heatmap_strategy, metric_name, param1_name, param2_name,
                start_date, end_date]:
        return go.Figure()

    try:
        if prices_json:
            prices = pd.read_json(io.StringIO(prices_json), convert_dates=True)
            prices.index = pd.to_datetime(prices.index)
        else:
            prices = get_prices()

        base_weights = {
            'gold': gold_w,
            'silver': silver_w,
            'bond': bond_w,
            'cash': cash_w,
        }

        total_weight = sum(base_weights.values())
        if abs(total_weight - 1.0) > 1e-6:
            factor = 1.0 / total_weight if total_weight > 0 else 1.0
            base_weights = {k: v * factor for k, v in base_weights.items()}

        heatmap_df = run_heatmap_sensitivity(
            prices, start_date, end_date,
            heatmap_strategy, metric_name,
            param1_name, param2_name,
            base_weights, initial_cash, monthly_contribution
        )

        if heatmap_df.empty:
            return go.Figure()

        param_labels = {
            'rebalance_threshold': '再平衡阈值',
            'bond_weight': '债券权重',
            'ma_period': '均线周期(天)',
            'risk_asset': '黄金目标权重',
            'lookback_period': '回看期(天)',
        }

        fig = px.imshow(
            heatmap_df,
            labels=dict(
                x=param_labels.get(param2_name, param2_name),
                y=param_labels.get(param1_name, param1_name),
                color=metric_name,
            ),
            text_auto='.3f',
            aspect='auto',
            color_continuous_scale='RdBu_r' if metric_name == '最大回撤' else 'RdYlGn',
        )

        strategy_labels = {
            'rebalance': '目标权重再平衡',
            'ma_timing': '均线择时',
            'risk_parity': '风险平价',
        }

        fig.update_layout(
            title=f'{strategy_labels.get(heatmap_strategy, heatmap_strategy)} - {metric_name} 参数敏感性热力图',
            margin=dict(l=80, r=50, t=80, b=50),
        )

        return fig
    except Exception as e:
        print(f"Heatmap error: {e}")
        import traceback
        traceback.print_exc()
        return go.Figure()


if __name__ == '__main__':
    app.run_server(debug=False, port=8166, host='0.0.0.0')
