import matplotlib.pyplot as plt
import numpy as np

# 1. manifold example
fig, ax = plt.subplots(figsize=(6,4))
theta = np.linspace(0,2*np.pi,200)
x = np.cos(theta)
y = 0.5*np.sin(theta)
ax.plot(x,y)
ax.scatter([0],[0],color='black')
ax.text(0,0,"φ(x)",fontsize=12)
ax.set_title("Smooth 1-D Manifold in R^2")
ax.set_aspect('equal')
ax.axis('off')
fig.savefig(r"C:\Users\DELL\Desktop\Post_PhD_Projects\Papers\Learning_Law\manifold_fig.pdf")
plt.close(fig)

# 2. law space ball
fig, ax = plt.subplots(figsize=(4,4))
circle = plt.Circle((0,0),1,fill=False)
ax.add_artist(circle)
ax.scatter([0.3],[0.4])
ax.text(0.3,0.5,"g1",fontsize=12)
ax.scatter([-0.2],[-0.1])
ax.text(-0.2,-0.2,"g2",fontsize=12)
ax.set_xlim(-1.2,1.2); ax.set_ylim(-1.2,1.2)
ax.set_aspect('equal'); ax.axis('off')
ax.set_title("Algebraic Law Space")
fig.savefig(r"C:\Users\DELL\Desktop\Post_PhD_Projects\Papers\Learning_Law\law_space_fig.pdf")
plt.close(fig)

# 3. learning pipeline
fig, ax = plt.subplots(figsize=(6,3))
ax.plot([0.1,0.3],[0.5,0.5],'-')
ax.text(0.1,0.5,"Form",ha='center',va='center',bbox=dict(facecolor='white'))
ax.text(0.3,0.5,"Law",ha='center',va='center',bbox=dict(facecolor='white'))
ax.plot([0.3,0.5],[0.5,0.5],'-')
ax.text(0.5,0.5,"Data",ha='center',va='center',bbox=dict(facecolor='white'))
ax.plot([0.5,0.7],[0.5,0.5],'-')
ax.text(0.7,0.5,"Understanding",ha='center',va='center',bbox=dict(facecolor='white'))
ax.axis('off')
ax.set_title("Learning Pipeline")
fig.savefig(r"C:\Users\DELL\Desktop\Post_PhD_Projects\Papers\Learning_Law\learning_pipeline_fig.pdf")
plt.close(fig)

('/mnt/data/manifold_fig.pdf','/mnt/data/law_space_fig.pdf','/mnt/data/learning_pipeline_fig.pdf')
