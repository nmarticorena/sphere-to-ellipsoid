import torch
import numpy as np
import matplotlib.pyplot as plt
import spatialmath as sm


class Ellipsoid:
    def __init__(self,mu, s1,s2, angle = 0):
        self.mu = mu # [1,2]
        self.s1 = s1
        self.s2 = s2
        self.R = torch.from_numpy(sm.SO2(angle, unit = "deg").A).float().cuda()

    def draw(self, n_points):
        theta = torch.linspace(0, 2* torch.pi, n_points).cuda()
        x = self.s1 * torch.cos(theta).cuda()
        y = self.s2 * torch.sin(theta).cuda()
        xy = torch.stack((x,y), dim = 1)
    
        xy = xy @ self.R.T + self.mu
        return xy

    def ratio(self):
        return (self.s1**2)/(self.s2**2)

    def f(self, p, t):
        return (self.s1 * p[0]/ (t + self.s1**2))**2 + (self.s2 * p[1]/ (t + self.s2**2))**2 - 1

    def df(self, p, t):
        return - 1 * (2 * (self.s1 * p[0])**2 / ((t + self.s1**3)**3)) - (2 * (self.s2 * p[1])**2 / ((t + self.s2**3)**3)) 


    def plot_f(self, query_point, n_points= 10_000):
        ts =  torch.linspace(-(self.s1**2), 0.2, n_points).cuda()
        # ts =  torch.linspace(-1, 1, n_points)
        f = torch.tensor([self.f(query_point, t) for t in ts]).cuda()
        return ts ,f

    def plot_g(self, query_point, n_points= 10_000):

        ts =  torch.linspace(-(self.s1**2), 0.2, n_points).cuda()
        s = self.s(ts)

        g = torch.tensor([self.g(query_point,t) for t in ts]).cuda()
        return s, g

    def add_lines(self, ax):
        ax.axvline(x = -1 * self.s1 ** 2)
        ax.axvline(x = -1 * self.s2 ** 2)

    def s(self, t):
        return t/(self.s2**2)

    def z(self, p):
        return torch.stack([p[0]/self.s1,p[1]/self.s2])

    def g(self, p, t):
        s = self.s(t)
        z = self.z(p)
        r = self.ratio()
        return self.compute_g(r,z,s)

    def compute_g(self, r, z, s):
        return ((r * z[0]) /(s + r) )**2 + (z[1]/(s + 1))**2 - 1

    def get_y(self, query_point):
        # Project query point to the s1,s2
        return self.R @ query_point - self.mu

    def solve_newton(self, point, t_guess, max_steps = 10):
        t = [t_guess]
        f = [self.f(point, t[-1])]
        points = [self.evaluate_t(t[-1], point)]
        # print(t)
        for _ in range(max_steps):
            t_n = t[-1]
            # print(t_n)
            t_next = t_n - (self.f(point,t_n) / self.df(point, t_n))
            # t.append(torch.clip(t_next, -(self.s2**2)+0.0001, 0))
            t.append(t_next)
            f.append(self.f(point, t[-1]))
            points.append(self.evaluate_t(t[-1], point))
            if (t[-1] - t[-2]).abs() < 1e-6:
                print(f"early stopping at {_ + 1}")
                break
        
        return torch.tensor(t), torch.tensor(f), torch.stack(points, dim = 0 )

    def solve_g(self, point, max_steps = 100):
        z = self.z(point)
        r = self.ratio()
        s = [0]
        g = [self.compute_g(r, z, s[-1])]
        s0 = z[1] - 1
        points = [self.evaluate_s(s[-1], point)]
        
        n0 = r * z[0]

        if g[0] <0:
            s1 = 0
        else:
            s1 = torch.sqrt(n0 ** 2 + z[1]**2)


        for _ in range(max_steps):
            s.append((s0 + s1) * 0.5)
            g.append(self.compute_g(r,z,s[-1]))
            points.append(self.evaluate_s(s[-1], point))

            if s[-1] == s0 or s[-1] == s1:
                break
            if g[-1] > 0:
                s0 = s[-1]
            elif g[-1] < 0:
                s1 = s[-1]
            else:
                break

        print(f"early stopping at {_ + 1}")

        return torch.tensor(s), torch.tensor(g), torch.stack(points, dim = 0)
                
            


    def evaluate_t(self, t, p):
        """Returns the point in the ellipsoid"""
        x0 = p[0] * self.s1 **2 / (self.s1**2 + t)
        x1 = p[1] * self.s2 **2 / (self.s2**2 + t)
        return torch.tensor([x0,x1]).cuda() @ self.R.T + self.mu

    def evaluate_s(self, s, p):
        t = s * self.s2 ** 2
        return self.evaluate_t(t, p)

    def get_distances(self, p, x):
        """
        p is the query point [1,2]
        x is the solution at each t [n_steps, 2]
        """
        return torch.norm(p - x, dim = 1)
        



if __name__  == "__main__":
    ellipsoid = Ellipsoid(torch.tensor([0.2,0.1]).cuda(),0.5,0.15, 0)

    for _ in range(100):
        # p = torch.tensor([0.4,0.5]).cuda()
        p = torch.rand(2).cuda()

        xy = ellipsoid.draw(40).cpu().numpy()
        fig, ax = plt.subplots(4,1, figsize = (15,15))

        ax[0].plot(xy[:,0], xy[:,1], label = "ellipsoid")
        ax[0].scatter(p.cpu().numpy()[0],p.cpu().numpy()[1], label = "query")
        ax[0].legend()
        ax[0].set_xlim(-1,1)
        ax[0].set_ylim(-1,1)

        p = ellipsoid.get_y(p)
        ts, f = ellipsoid.plot_f(p)
        ax[1].plot(ts.cpu(), f.cpu().numpy())
        ax[1].set_ylabel("F(t)")
        ax[1].set_xlabel("t")
        ax[1].axhline(y=0)
        ax[1].set_ylim(-1.1,5)
        ax[1].axvline(x=-0.04)
        ax[1].axvline(x=-0.01)
        ax[1].axvline(x=-0.0027)

        s, g = ellipsoid.plot_g(p)
        ax[2].plot(s.cpu(), g.cpu())
        ax[2].set_ylabel("G(s)")
        ax[2].set_xlabel("s")
        ax[2].axhline(y=0)
        ax[2].set_ylim(-1.1,5)
        ax[2].axvline(x=-0.04)
        ax[2].axvline(x=-0.01)
        ax[2].axvline(x=-0.0027)


        t_guess = -ellipsoid.s2**2 + ellipsoid.s2 * p[1]

        t, f, x = ellipsoid.solve_newton(p ,t_guess, max_steps = 100)
        ax[1].plot(t.cpu(), f.cpu(), color = "red" ,label = "Newton")
        ax[1].legend()


        s, g, x_2 = ellipsoid.solve_g(p ,max_steps = 100)
        ax[2].plot(s.cpu(), g.cpu(), color = "red" ,label = "Bisection")
        ax[2].legend()

        ax[0].plot(x.cpu()[:,0], x.cpu()[:,1], label = "Solution")
        ax[0].scatter(x.cpu()[-1,0], x.cpu()[-1,1])
        ax[0].plot(x_2.cpu()[:,0], x_2.cpu()[:,1], label = "Bisection")
        ax[0].scatter(x_2.cpu()[-1,0], x_2.cpu()[-1,1])
        ax[0].legend()

        ax[3].plot(range(0, x.shape[0]),ellipsoid.get_distances(p, x).cpu(), label = "Newton")
        ax[3].plot(range(0, x_2.shape[0]),ellipsoid.get_distances(p, x_2).cpu(), label = "Bisection")
        ax[3].set_xlabel("steps")
        ax[3].set_ylabel("Euclidean distance")
        ax[3].legend()
        
     
        plt.savefig(f"Newton_{_}.png")
