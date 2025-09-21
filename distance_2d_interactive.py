from distance_2d import Ellipsoid
import torch
import matplotlib.pyplot as plt

ellipsoid = Ellipsoid(torch.tensor([0.2,0.1]).cuda(),0.5,0.15, 0)

xy = ellipsoid.draw(40).cpu().numpy()

fig, ax = plt.subplots(2,1, figsize = (15,15))
ax[0].plot(xy[:,0], xy[:,1], label = "ellipsoid")
ellipsoid.add_lines(ax[1])

colors = plt.cm.tab10.colors  # 10 distinct colors from tab10 colormap
num_colors = len(colors)

for i in range(10):
    p = torch.rand(2).cuda()

    

    ax[0].scatter(p.cpu().numpy()[0],p.cpu().numpy()[1], color = colors[i])
    ax[0].legend()
    ax[0].set_xlim(-1,1)
    ax[0].set_ylim(-1,1)

    p = ellipsoid.get_y(p)
    ts, f = ellipsoid.plot_f(p)
    ax[1].plot(ts.cpu(), f.cpu().numpy(), color = colors[i])
    ax[1].set_ylabel("F(t)")
    ax[1].set_xlabel("t")
    ax[1].axhline(y=0)
    ax[1].set_ylim(-1.1,5)
   
    
    t_guess = -ellipsoid.s2**2 + ellipsoid.s2 * p[1]
    t, f, x = ellipsoid.solve_newton(p ,t_guess, max_steps = 100)
    ax[0].plot(x.cpu()[:,0], x.cpu()[:,1],linestyle="--" ,color = colors[i])


    s, g, x_2 = ellipsoid.solve_g(p ,max_steps = 100)

    ax[0].scatter(x_2.cpu()[-1,0], x_2.cpu()[-1,1], color = colors[i])
    ax[0].plot(x_2.cpu()[:,0], x_2.cpu()[:,1], color = colors[i])

plt.savefig(f"F.png")
