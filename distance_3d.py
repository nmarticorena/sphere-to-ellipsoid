import torch
import numpy as np
import matplotlib.pyplot as plt
import spatialmath as sm
import open3d as o3d


class Ellipsoid:
    def __init__(self,mu, s1,s2,s3):
        self.mu = mu # [1,2]
        self.e = torch.tensor([s1,s2,s3]).cuda()
        self.R = torch.from_numpy(sm.SO3.Rand(1, unit = "deg").A).float().cuda()

    def draw(self, res = 4):
        ellipsoid = o3d.geometry.TriangleMesh.create_sphere(resolution = res)

        points = np.asarray(ellipsoid.vertices)
        new_points = points @ np.diag(self.e.cpu().numpy())
        ellipsoid.vertices = o3d.utility.Vector3dVector(new_points)
        ellipsoid = ellipsoid.rotate(self.R.cpu().numpy())
        ellipsoid = ellipsoid.translate(self.mu.cpu().numpy())
        return ellipsoid
    
    def get_y(self, query_point):
        return self.R @ query_point - self.mu

    def g(self, p ,t):
        s = t / self.e[-1]
        z = p / self.e
        r = (self.e / self.e[-1]) ** 2

        a = (r * z) / (s + r)

        return torch.sum(a**2 ) - 1

    def g_s(self, z, s, r):
        ratio = (r * z) / (s + r)
        return torch.sum(ratio ** 2, dim = -1) - 1


    def plot_g(self, p, n_sample = 10_000):
        ts = torch.linspace(-(self.e[0] **2), 0, n_sample).cuda()
        s =  ts/self.e[-1]
        g = torch.tensor([self.g(p, t) for t in ts]).cuda()

        return s, g

    def add_lines(self, ax):
        e = -1 * torch.pow(self.e, 2).cpu()

        ax.axvline(x = e[0])
        ax.axvline(x = e[1])
        ax.axvline(x = e[2])

    def solve_g(self, p, max_steps = 100):
        z = p / self.e
        r = self.e / self.e[-1]
        s = [torch.tensor(0)]
        g = [self.g_s(z, s[-1], r)]

        points = [self.evaluate_s(s[-1], p)]

        g_pos = (g[-1]>=0)
        s_i = torch.zeros((2), device = r.device) # s_0, s_1
        breakpoint()
        s_i[0] = z[-1] - 1
        
        n = z * r

        if g[0] > 0:
            s_i[1] = torch.linalg.norm(n, dim = -1) - 1
        
        for _ in range(max_steps):
            s.append(torch.mean(s_i))
            g.append(self.g_s(z, s[-1], r))
            points.append(self.evaluate_s(s[-1], p))

            # if s[-1] == s_i[0] or s[-1] == s_i[1]:
            #     break
            if g[-1] > 0:
                s_i[0] = s[-1]
            elif g[-1] < 0:
                s_i[1] = s[-1]
            # else:
                # break

        print(f"early stopping at {_ + 1}")
        return torch.tensor(s), torch.tensor(g), torch.stack(points, dim = 0)


    def get_distances(self, p, x):
        return torch.norm(p-x, dim = 1)


    def evaluate_t(self, t, p):
        x = p * self.e ** 2 / (self.e ** 2 + t)
        return x @ self.R.T + self.mu


    def evaluate_s(self, s, p):
        t = s * self.e[-1] ** 2
        return self.evaluate_t(t, p)




if __name__  == "__main__":

    for _ in range(100):

        ellipsoid = Ellipsoid(torch.tensor([0.,0., 0.]).cuda(),3,2,1e-9)

        p = torch.rand(3).cuda()
        p = ellipsoid.get_y(p)
        pcd = ellipsoid.draw(100)

        fig, ax = plt.subplots(3,1, figsize = (15,15))

        s, g = ellipsoid.plot_g(p)
        ax[1].plot(s.cpu(), g.cpu())
        ax[1].set_ylabel("G(s)")
        ax[1].set_xlabel("s")
        ax[1].axhline(y=0)
        ax[1].set_ylim(-1.1,5)
        ellipsoid.add_lines(ax[1])

        s, g, x_2 = ellipsoid.solve_g(p ,max_steps = 100)
        ax[1].plot(s.cpu(), g.cpu(), color = "red" ,label = "Bisection")
        ax[1].legend()

        
        ax[2].plot(range(0, x_2.shape[0]),ellipsoid.get_distances(p, x_2).cpu(), label = "Bisection")
        ax[2].set_xlabel("steps")
        ax[2].set_ylabel("point-to-ellipsoid distance")
        ax[2].legend()


        plt.show()

        closer = o3d.geometry.PointCloud()
        closer.points = o3d.utility.Vector3dVector(x_2.cpu().numpy())

        o3d.visualization.draw_geometries([pcd, closer])

