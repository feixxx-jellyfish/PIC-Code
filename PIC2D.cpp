#include <iostream>
#include <cmath>
#include <vector>
#include <random>
#include <complex>
#include <fstream>
#include <iomanip>
using namespace std;

struct Particle {
    double x,y;
    double vx,vy;
    int pm;
};


// Flatten 2D indexing
inline int idx(int i,int j,int NGy){ return i*NGy + j; }

void poisson_fft_2D(const vector<vector<double>>& rho,
                           vector<vector<double>>& phi,
                           int NGx,int NGy,
                           double dx,double dy)
{
    using cd = complex<double>;
    int N = NGx*NGy;

    // flatten rho and remove mean
    vector<cd> rho_flat(N);
    double mean = 0.0;
    for(int i=0;i<NGx;i++)
        for(int j=0;j<NGy;j++){
            rho_flat[idx(i,j,NGy)] = rho[i][j];
            mean += rho[i][j];
        }
    mean /= N;
    for(int k=0;k<N;k++) rho_flat[k] -= mean;

    // forward FFT (naive O(N^2) 2D)
    vector<cd> rho_k(N);
    for(int kx=0;kx<NGx;kx++){
        for(int ky=0;ky<NGy;ky++){
            cd sum = 0.0;
            for(int nx=0;nx<NGx;nx++){
                for(int ny=0;ny<NGy;ny++){
                    double theta = -2.0*M_PI*(kx*nx/ (double)NGx + ky*ny/(double)NGy);
                    sum += rho_flat[idx(nx,ny,NGy)] * cd(cos(theta), sin(theta));
                }
            }
            rho_k[idx(kx,ky,NGy)] = sum;
        }
    }

    // Solve Poisson in k-space
    vector<cd> phi_k(N);
    for(int kx=0;kx<NGx;kx++){
        int kx_shift = (kx <= NGx/2) ? kx : kx - NGx;
        double kx_phys = 2.0*M_PI*kx_shift/(NGx*dx);
        for(int ky=0;ky<NGy;ky++){
            int ky_shift = (ky <= NGy/2) ? ky : ky - NGy;
            double ky_phys = 2.0*M_PI*ky_shift/(NGy*dy);
            double k2 = kx_phys*kx_phys + ky_phys*ky_phys;
            int id = idx(kx,ky,NGy);
            if(k2==0.0) phi_k[id] = 0.0;
            else phi_k[id] = rho_k[id]/k2;
        }
    }

    // inverse FFT
    for(int nx=0;nx<NGx;nx++){
        for(int ny=0;ny<NGy;ny++){
            cd sum = 0.0;
            for(int kx=0;kx<NGx;kx++){
                for(int ky=0;ky<NGy;ky++){
                    double theta = 2.0*M_PI*(kx*nx/(double)NGx + ky*ny/(double)NGy);
                    sum += phi_k[idx(kx,ky,NGy)] * cd(cos(theta), sin(theta));
                }
            }
            phi[nx][ny] = real(sum)/N;
        }
    }
}




int main() {
    cout<<"Starting"<<endl;
    
    double Lx=2*M_PI; // domain length 
    double Ly=2*M_PI; //domain height
    double DT=.05;
    int NT=100;
    int NGx=32; // number of grid cells in x
    int NGy=32; // num cells in y
    int particles_per_cell = 20;

    int N= NGx * NGy * particles_per_cell; // number of particles
    double WP=1.0;
    double QM=-1.0;  //charge-to-mass ratio
    double V0=0.2;
    double VT=0.0;  //initial thermal velocity

    double XP1=1;
    double V1=0.0;
    int mode=1;

    double Q= (WP*WP)/(QM*(static_cast<double>(N)/(Lx*Ly))); //particle charge
    double rho_back=-Q*N/(Lx*Ly); // background ion charge density
    double dx=Lx/NGx; //spacing
    double dy = Ly/NGy;

    // initial loading for the 2 Stream instability
    //Create particles evenly spaced in x
    // velocities = thermal spread plus alternating drift

    vector<Particle> particles(N);

    // Generate random thermal velocity
    random_device rd;
    mt19937 gen(rd());
    normal_distribution<double> normal_dist(0.0, 1.0);

    // Create evenly spaced positions
    uniform_real_distribution<double> uniform_x(0.0, Lx);
    uniform_real_distribution<double> uniform_y(0.0,Ly);

    for (int i=0; i<N; i++){
        particles[i].x = uniform_x(gen);
        particles[i].y = uniform_y(gen);
    }

    for(int i=0; i<N; i++){
        particles[i].vx = VT * normal_dist(gen);
        particles[i].vy = VT * normal_dist(gen);
    }

    //alternating drift
    for(int i=0; i<N; i++){
        particles[i].pm = (i % 2 == 0) ? -1:1;
        particles[i].vx += particles[i].pm * V0;
    }


    // Perturbation
    for(int i=0; i<N; i++){
        double phase = 2.0 * M_PI * particles[i].x / Lx*mode;
        particles[i].vx += V1 * sin(phase);
        particles[i].x += XP1 * (Lx/N) * sin(phase);
       }  //adds a wave-like disturbace to velocities and positions so they don't always remain uniform


    ofstream fout("phase_space_2D.csv");
    fout<< "timestep,particle,x,y,vx,vy,WE,KE,tot_charge\n";

    // Main computational cycle

    for(int it=0; it<NT; it++){
        // Step 1: deposit charge
        vector<vector<double>> rho(NGx, vector<double>(NGy, rho_back)); //start with background charge

        for(int p=0; p<N; p++){
            double lc_x = particles[p].x / dx;  //position in x
            double lc_y = particles[p].y / dy;

            int i = floor(lc_x);
            int j = floor(lc_y);

            int i2 = i+1;
            int j2 = j+1;

            double fx=lc_x-i; //distance into cell (x)
            double fy=lc_y-j; //distance into cell (y)

            double wx1 = 1.0 - fx;
            double wx2 = fx;
            double wy1 = 1.0 - fy;
            double wy2 = fy;            

            // periodic wrap
            if (i < 0) i += NGx;   
            if (i >= NGx) i -= NGx;
            if (i2 < 0) i2 += NGx;
            if (i2 >= NGx) i2 -= NGx;

            if (j < 0) j += NGy;   
            if (j >= NGy) j -= NGy;
            if (j2 < 0) j2 += NGy;
            if (j2 >= NGy) j2 -= NGy;

            double charge_norm = Q / (dx * dy);

            // deposit to four surrounding nodes
            rho[i ][j ] += charge_norm * wx1 * wy1;
            rho[i2][j ] += charge_norm * wx2 * wy1;
            rho[i ][j2] += charge_norm * wx1 * wy2;
            rho[i2][j2] += charge_norm * wx2 * wy2;

        }

        // Step 2: solve poisson
        
        vector<vector<double>> Phi(NGx, vector<double>(NGy, 0.0));  
        
        poisson_fft_2D(rho, Phi, NGx, NGy, dx, dy);

        // Step 3: Electric field
        vector<vector<double>> Ex(NGx, vector<double>(NGy, 0.0));
        vector<vector<double>> Ey(NGx, vector<double>(NGy, 0.0));

        for (int i = 0; i < NGx; i++){
            int ip = (i + 1) % NGx;

            for(int j=0; j<NGy; j++){
                int jp = (j+1) % NGy;

                Ex[i][j] = -(Phi[ip][j] - Phi[i][j]) / dx;
                Ey[i][j] = -(Phi[i][jp] - Phi[i][j]) / dy;
            }
        }

        // Step 4: Interpolate field to particles and push v
        for (int p=0; p<N; p++){
            double lc_x = particles[p].x / dx;
            double lc_y = particles[p].y / dy;

            int i = floor(lc_x);
            int j = floor(lc_y);

            int ip = (i+1) % NGx;
            int jp = (j+1)% NGy;

            double wx2 = lc_x -1;
            double wx1 = 1.0 - wx2;
            double wy2 = lc_y -j;
            double wy1 = 1.0 - wy2;

            // periodic wrap
            if(i < 0)     i += NGx;
            if(i >= NGx)  i -= NGx;
            if(ip < 0)    ip += NGx;
            if(ip >= NGx) ip -= NGx;

            if(j < 0)     j += NGy;
            if(j >= NGy)  j -= NGy;
            if(jp < 0)    jp += NGy;
            if(jp >= NGy) jp -= NGy;

            double Ex_p = Ex[i][j]*wx1*wy1 + Ex[ip][j]*wx2*wy1 + Ex[i][jp]*wx1*wy2 + Ex[ip][jp]*wx2*wy2;

            double Ey_p = Ey[i][j]*wx1*wy1 + Ey[ip][j]*wx2*wy1 + Ey[i][jp]*wx1*wy2 + Ey[ip][jp]*wx2*wy2;

            // Push velocities
            particles[p].vx += QM * Ex_p * DT;
            particles[p].vy += QM * Ey_p * DT;
        }

        // Step 5: move particles
        for(int i=0; i<N; i++){
            particles[i].x += particles[i].vx * DT;
            particles[i].y += particles[i].vy*DT;

            //any particles that leave the domain, wrap around
            if (particles[i].x < 0) particles[i].x += Lx;
            if (particles[i].x >= Lx) particles[i].x -= Lx;
            if (particles[i].y < 0) particles[i].y += Ly;
            if (particles[i].y >= Ly) particles[i].y -= Ly;
        }

        double WE = 0.0;
        for (int j = 0; j < NGy; j++){
            for(int i =0; i<NGx; i++){
                double Exg = Ex[i][j];
                double Eyg = Ey[i][j];
                WE += 0.5 * (Exg*Exg + Eyg*Eyg);
            }
        }
        WE *= dx * dy;

        // compute total charge
        double total_charge = 0.0;
        for (int j=0;j<NGy;j++){
            for (int i=0; i<NGx;i++){
                total_charge += rho[i][j] * dx * dy;
            }
        }

        // compute kinetic energy (assuming unit mass)
        double KE = 0.0;
        for (int i = 0; i < N; i++){
            KE += 0.5 * (particles[i].vx * particles[i].vx + particles[i].vy*particles[i].vy);
        }

        for (int i = 0; i < N; i++) {
            fout << it << ","
            << i << ","
            << particles[i].x << ","
            << particles[i].y << ","
            << particles[i].vx << ","
            << particles[i].vy << ","
            << WE << ","
            << KE << ","
            << total_charge
            << "\n";
        }

    }
    fout.close();
    cout<<"ending"<<endl;
}