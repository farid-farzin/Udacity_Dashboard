import plotly.graph_objs as go
import plotly.offline as offline_py

offline_py.init_notebook_mode(connected=True)

class MomentumHelper:

    def __init__(self):
        self.config = self.generate_config()
          
        self.color_scheme = {
            'df_line': 'black',
            'df_header': 'lightblue',
            'df_value': 'white',
            'major_line': 'green',
            'minor_line': 'red'
        }

    def generate_config(self):
        return {'scrollZoom': True, 'displayModeBar': True}


    def _generate_stock_trace(self, prices):
        return go.Scatter(
            name='Index',
            x=prices.index,
            y=prices,
            line={'color': self.color_scheme['major_line']}
        )

    def _generate_traces(self, name_df_color_data):
        traces = []

        for name, df, color in name_df_color_data:
            traces.append(go.Scatter(
                name=name,
                x=df.index,
                y=df,
                mode='lines',
                line={'color': color}
            ))
        return traces

    def plot_stock(self, prices, title):
        fig = go.Figure()
        fig.update_layout(title=title)
        stock_trace = self._generate_stock_trace(prices)
        fig.add_trace(stock_trace)
        return fig

    def print_dataframe(self, df, n_rows=10, n_columns=3):
        missing_val_str = '...'
        formatted_df = df.iloc[:n_rows, :n_columns].applymap('{:.3f}'.format)

        if len(df.columns) > n_columns:
            formatted_df[missing_val_str] = [missing_val_str]*len(formatted_df.index)
        if len(df.index) > n_rows:
            formatted_df.loc[missing_val_str] = [missing_val_str]*len(formatted_df.columns)

        trace = go.Table(
            type='table',
            columnwidth=[1, 3],
            header={
                'values': [''] + list(formatted_df.columns.values),
                'line': {'color': self.color_scheme['df_line']},
                'fill': {'color': self.color_scheme['df_header']},
                'font': {'size': 13}
            },
            cells={
                'values': formatted_df.reset_index().values.T,
                'line': {'color': self.color_scheme['df_line']},
                'fill': {'color': [self.color_scheme['df_header'], self.color_scheme['df_value']]},
                'font': {'size': 13}
            }
        )
        table_fig = go.Figure()  

        table_fig.add_trace(trace)
        return table_fig

    def plot_resampled_prices(self, df_resampled, df, title):
        fig = go.Figure()
        fig.update_layout(title=title)
        traces = self._generate_traces([
            ('Monthly Close', df_resampled, self.color_scheme['major_line']),
            ('Close', df, self.color_scheme['minor_line'])
        ])
        for trace in traces:
            fig.add_trace(trace)
        return fig

    def plot_returns(self, returns, title):
        fig = go.Figure()
        fig.update_layout(title=title)
        traces = self._generate_traces([
            ('Returns', returns, self.color_scheme['major_line'])
        ])
        for trace in traces:
            fig.add_trace(trace)
        return fig

    def plot_shifted_returns(self, df_shited, df, title):
        fig = go.Figure()
        fig.update_layout(title=title)
        traces = self._generate_traces([
            ('Shifted Returns', df_shited, self.color_scheme['major_line']),
            ('Returns', df, self.color_scheme['minor_line'])
        ])
        for trace in traces:
            fig.add_trace(trace)
        return fig

    def print_top(self, df, name, top_n=10):
        top_values = ', '.join(df.sum().sort_values(ascending=False).index[:top_n].values.tolist())
        return '{} Most {}: {}'.format(top_n, name, top_values)

