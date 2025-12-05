#include <iostream>
#include <cmath>
#include <vector>
#include <random>
#include <complex>
#include <fstream>
#include <iomanip>
using namespace std;

// Inputs:
//   rho (length NG)  - charge density on grid (with units consistent with your code)
//   phi (length NG)  - output potential (will be written)
//   NG, dx           - grid size and spacing
void poisson_fft(const vector<double>& rho, vector<double>& phi, int NG, double dx)
{
    const complex<double> I(0.0, 1.0);

    // 1) copy rho and remove mean 
    vector<complex<double>> rho_n(NG);
    double mean = 0.0;
    for (int i = 0; i < NG; ++i) mean += rho[i];
    mean /= double(NG);
    for (int i = 0; i < NG; ++i) rho_n[i] = complex<double>(rho[i] - mean, 0.0);

    // 2) forward DFT 
    vector<complex<double>> rho_k(NG, complex<double>(0.0, 0.0));
    for (int k = 0; k < NG; ++k) {
        complex<double> sum = 0.0;
        for (int n = 0; n < NG; ++n) {
            double theta = -2.0 * M_PI * double(k) * double(n) / double(NG);
            sum += rho_n[n] * complex<double>(cos(theta), sin(theta));
        }
        rho_k[k] = sum;
    }

    // 3) solve Poisson in k-space 
    vector<complex<double>> phi_k(NG, complex<double>(0.0, 0.0));
    phi_k[0] = complex<double>(0.0, 0.0); // set DC component to zero 
    for (int k = 1; k < NG; ++k) {
        double denom = 2.0 - 2.0 * cos(2.0 * M_PI * double(k) / double(NG)); 
        phi_k[k] = rho_k[k] * (dx * dx) / denom;
    }

    // 4) inverse DFT to get phi(x)
    for (int n = 0; n < NG; ++n) {
        complex<double> sum = 0.0;
        for (int k = 0; k < NG; ++k) {
            double theta = 2.0 * M_PI * double(k) * double(n) / double(NG);
            sum += phi_k[k] * complex<double>(cos(theta), sin(theta));
        }
        phi[n] = real(sum) / double(NG); // normalize by NG
    }
}




int main() {
    cout<<"Starting"<<endl;

    ofstream rho_out("rho_grid_times.csv");
    rho_out << std::scientific << std::setprecision(8);
    ofstream rhoout("rho_data.csv");
    rhoout << std::scientific << std::setprecision(8);
    ofstream Eout("E_data.csv");
    Eout << std::scientific << std::setprecision(8);

    double L=2*M_PI; // domain length 
    double DT=.05;
    int NT=1000;
    // int NTOUT=25;
    int NG=64; // number of grid cells

    int N=2000; // number of particles
    double WP=1.0;
    double QM=-1.0;  //charge-to-mass ratio
    double V0=0.2;
    double VT=0.0;  //initial thermal velocity

    double XP1=1;
    double V1=0.0;
    int mode=1;

    double Q= (WP*WP)/(QM*(static_cast<double>(N)/L)); //particle charge
    float rho_back=-Q*N/L; // background ion charge density
    float dx=L/NG; //spacing

    // initial loading for the 2 Stream instability
    //Create particles evenly spaced in x
    // velocities = thermal spreat plus alternating drift

    vector<double> xp(N);
    vector<double> vp(N);
    vector<int> pm(N);

    // Create evenly spaced positions
    double dx_particle = L/N;
    for (int i=0; i<N; i++){
        xp[i] = i * dx_particle;
    }

    // Generate random thermal velocity
    random_device rd;
    mt19937 gen(rd());
    normal_distribution<double> normal_dist(0.0, 1.0);

    for(int i=0; i<N; i++){
        vp[i] = VT * normal_dist(gen);
    }

    //alternating drift
    for(int i=0; i<N; i++){
        pm[i] = (i%2 == 0) ? -1 : 1;
    }

    // add drift velocity
    for(int i=0; i<N; i++){
        vp[i] += pm[i] * V0;
    }

    // Perturbation

    for(int i=0; i<N; i++){
        double phase = 2.0 * M_PI * xp[i] / L*mode;
        vp[i] += V1 * sin(phase);
        xp[i] += XP1 * (L/N) * sin(phase);
       }  //adds a wave-like disturbace to velocities and positions so they don't always remain uniform

    //Poisson Matrix
    //int M = NG-1;

    ofstream fout("phase_space.csv");
    fout<< "timestep,particle,xp,vp,WE,KE,tot_charge\n";

    // Main computational cycle

    for(int it=0; it<NT; it++){
        // Step 1: move particles
        for(int i=0; i<N; i++){
            xp[i] += vp[i] * DT;

            //any particles that leave the domain, wrap around
            if(xp[i]<0) xp[i] += L;
            if (xp[i] >= L) xp[i] -=L;
        }

        // Step 2: deposite charge
        vector<double> rho(NG, rho_back); //start with background charge

        for(int i=0; i<N; i++){
            double lc = xp[i] / dx;
            int g1 = floor(lc);
            int g2 = g1 + 1;

            double delta = lc - g1;
            double w1 = 1.0 - delta;   // left cell
            double w2 = delta;         // right cell

            // periodic wrap
            if (g1 < 0)     g1 += NG;   
            if (g1 >= NG)   g1 -= NG;
            if (g2 < 0)     g2 += NG;
            if (g2 >= NG)   g2 -= NG;

            rho[g1] += (Q/dx) * w1;
            rho[g2] += (Q/dx) * w2;

        }

        // Step 3: solve poisson
        vector<double>RHS(NG-1);
        for(int i=0; i<NG-1; i++){
            RHS[i]=-rho[i]*dx*dx;
        }

        for (int j = 0; j < NG; ++j) {
            rho_out << rho[j];
            if (j < NG-1) rho_out << ",";
        }
        rho_out << "\n";

        //solve Poisson * Phi = RHS
        vector<double> Phi(NG);  
        
        poisson_fft(rho, Phi, NG, dx);

        // Step 4: Electric field
        vector<double> Eg(NG);
        for (int i = 0; i < NG; i++){
            int ip = (i + 1) % NG;
            Eg[i] = -(Phi[ip] - Phi[i]) / dx;
        }

        // Step E: Interpolate field to particles and push v
        for (int i=0; i<N; i++){
            double lc = xp[i] / dx;
            int g1 = floor(lc);
            int g2 = g1 + 1;

            double delta = lc - g1;
            double w1 = 1.0 - delta;
            double w2 = delta;

            // periodic wrap
            if (g1 < 0)     g1 += NG;
            if (g1 >= NG)   g1 -= NG;
            if (g2 < 0)     g2 += NG;
            if (g2 >= NG)   g2 -= NG;

            double Ep = Eg[g1] * w1 + Eg[g2] * w2;

            vp[i] += QM * Ep * DT;
        }

        double WE = 0.0;
        for (int i = 0; i < NG; i++) WE += 0.5 * Eg[i] * Eg[i];
        WE *= dx;

        // compute total charge
        double total_charge = 0.0;
        for (int i = 0; i < NG; i++) total_charge += rho[i] * dx;

        // compute kinetic energy (assuming unit mass)
        double KE = 0.0;
        for (int i = 0; i < N; i++) KE += 0.5 * vp[i] * vp[i];

        for (int i = 0; i < N; i++) {
            fout << it << "," << i << "," << xp[i] << "," << vp[i] <<","<<WE<<","<<KE<<","<<total_charge << "\n";
        }

        
        for(int i=0;i<NG;i++){
            rhoout << rho[i];
            if(i<NG-1) rhoout << ",";
        }
        rhoout << "\n";

        for(int i=0;i<NG;i++){
            Eout << Eg[i];
            if(i<NG-1) Eout << ",";
        }
        Eout << "\n";


        // after computing rho, Phi, Eg
        // total charge, min/max checks
        double rmin = 1e300, rmax = -1e300;
        double emin = 1e300, emax = -1e300;

        for (int i = 0; i < NG; ++i) {
            total_charge += rho[i] * dx;
            rmin = min(rmin, rho[i]);
            rmax = max(rmax, rho[i]);
            emin = min(emin, Eg[i]);
            emax = max(emax, Eg[i]);
        }

        if (it % 20 == 0) {
            cout << "it=" << it
                 << " total_charge=" << total_charge
                 << " rho_min/max=" << rmin << "/" << rmax
                 << " Eg_min/max=" << emin << "/" << emax
                 << endl;
        }

    }
    fout.close();
    rho_out.close();
    rhoout.close();
    Eout.close();
    cout<<"ending"<<endl;
}