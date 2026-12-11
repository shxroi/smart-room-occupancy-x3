"""Interactive schematic; node heights and person positions are illustrative."""

import plotly.graph_objects as go
from .sensor_characteristics import CHARACTERISTICS

NODES = {"S1": (1.0, 1.5, .85), "S2": (3.6, 1.5, .85),
         "S3": (1.0, 4.5, .85), "S4": (3.6, 4.5, .85),
         "S5": (2.3, 3, 1.1), "S6": (2.3, .15, 2.4), "S7": (2.3, 5.85, 2.4)}


def room_figure(readings, selected_channel, selected_features, prediction):
    fig = go.Figure()
    def line(x, y, z, color="#94A3B8", width=4):
        fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="lines",
                                  line=dict(color=color, width=width), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Mesh3d(x=[0,4.6,4.6,0], y=[0,0,6,6], z=[0]*4,
                            i=[0,0], j=[1,2], k=[2,3], color="#E2E8F0", opacity=.4,
                            hoverinfo="skip", showlegend=False))
    for z in [0, 2.7]:
        line([0,4.6,4.6,0,0], [0,0,6,6,0], [z]*5)
    for x,y in [(0,0),(4.6,0),(4.6,6),(0,6)]:
        line([x,x],[y,y],[0,2.7])
    for node,(x,y,z) in NODES.items():
        if node in ("S1","S2","S3","S4"):
            line([x-.5,x+.5,x+.5,x-.5,x-.5], [y-.35,y-.35,y+.35,y+.35,y-.35], [.75]*5, "#A16207", 6)
        texts=[]
        for f,v in readings.items():
            if f.startswith(node+"_"):
                kind=f.split("_",1)[1]
                label,unit,_=CHARACTERISTICS[kind]
                value=("Motion" if v else "No motion") if kind=="PIR" else f"{v:.4g} {unit}"
                texts.append(f"{label}: {value}" + (" · RNN input" if f in selected_features else ""))
        active=selected_channel.startswith(node+"_")
        fig.add_trace(go.Scatter3d(x=[x],y=[y],z=[z],mode="markers+text",text=[node],
            textposition="top center",marker=dict(size=10 if active else 7,color="#2563EB" if active else "#64748B"),
            hovertext=["<br>".join(texts)],hoverinfo="text",showlegend=False))
    for x,y in [(1.0,2.15),(3.6,2.15),(1.0,3.85)][:int(prediction["pred_class"])]:
        line([x,x],[y,y],[.15,1.25],"#0D9488",12)
        fig.add_trace(go.Scatter3d(x=[x],y=[y],z=[1.5],mode="markers",
            marker=dict(size=9,color="#0D9488"),hovertext=["Illustrative occupant position"],hoverinfo="text",showlegend=False))
    hvac=prediction["hvac"]
    fig.update_layout(title=f"Predicted: {prediction['pred_class']} people · HVAC: {hvac['label']} ({hvac['score']:.1f}/100)",
        height=540,margin=dict(l=0,r=0,b=0,t=50),uirevision="room-camera",
        scene=dict(xaxis=dict(title="Width (m)",range=[0,4.6]),yaxis=dict(title="Length (m)",range=[0,6]),
                   zaxis=dict(title="Height (illustrative)",range=[0,3]),aspectmode="data",
                   camera=dict(eye=dict(x=1.5,y=-1.7,z=1.3))))
    return fig
