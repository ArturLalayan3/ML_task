import pandas as pd
import plotly.graph_objects as go
import os

def visualize_data():
    # 1. Կարդում ենք ձեր ստեղծած CSV ֆայլը
    if not os.path.exists('data/dataset.csv'):
        print("Սխալ: 'data/dataset.csv' ֆայլը չի գտնվել:")
        return

    df = pd.read_csv('data/dataset.csv')

    # 2. Ստեղծում ենք 3D Scatter գրաֆիկը
    fig = go.Figure()

    # Ավելացնում ենք Class 0 (օրինակ՝ կապույտ)
    class0 = df[df['target'] == 0]
    fig.add_trace(go.Scatter3d(
        x=class0['x'], y=class0['y'], z=class0['z'],
        mode='markers',
        marker=dict(size=4, color='blue', opacity=0.7),
        name='Class 0 (Spiral A)'
    ))

    # Ավելացնում ենք Class 1 (օրինակ՝ կարմիր)
    class1 = df[df['target'] == 1]
    fig.add_trace(go.Scatter3d(
        x=class1['x'], y=class1['y'], z=class1['z'],
        mode='markers',
        marker=dict(size=4, color='red', opacity=0.7),
        name='Class 1 (Spiral B)'
    ))

    # 3. Ձևավորում (Dark Theme և պիտակներ)
    fig.update_layout(
        title="3D Synthetic Spiral Dataset",
        template="plotly_dark",
        scene=dict(
            xaxis_title='Feature X',
            yaxis_title='Feature Y',
            zaxis_title='Feature Z'
        ),
        margin=dict(l=0, r=0, b=0, t=40)
    )

    # 4. Պահպանում ենք որպես HTML ֆայլ
    os.makedirs('outputs', exist_ok=True)
    fig.write_html('outputs/scatter3d.html')
    print("✅ Գրաֆիկը պատրաստ է: Բացեք 'outputs/scatter3d.html' ֆայլը ձեր բրաուզերով:")
    
    # Ավտոմատ բացել բրաուզերը (ըստ ցանկության)
    fig.show()

if __name__ == "__main__":
    visualize_data()