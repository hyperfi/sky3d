// Checks every Fourier derivative path against a naive host DFT.
// Build and run in Linux/WSL from the repository root:
//   nvcc -O3 -std=c++17 -arch=native CUDA/tests/derivative_kernels.cu -lcufft -o /tmp/derivative_kernels
//   /tmp/derivative_kernels
// Exit status is nonzero if any relative error exceeds 1e-12.
#include "../sky_gpu.cu"
#include <complex>
#include <random>

using C=std::complex<double>;

static std::vector<C> reference(const std::vector<C>& in,int nx,int ny,int nz,int ns,int axis,
                                double h,bool curvature){
  const int dims[3]={nx,ny,nz},n=dims[axis];
  const int stride=axis==0?1:(axis==1?nx:nx*ny);
  const size_t g=size_t(nx)*ny*nz;
  std::vector<C> out(in.size()),line(n),spectrum(n);
  for(size_t block=0;block<2*size_t(ns);block++)
    for(size_t cell=0;cell<g;cell++){
      int coord=int(cell/stride)%n;
      if(coord) continue;
      for(int j=0;j<n;j++) line[j]=in[block*g+cell+size_t(j)*stride];
      for(int k=0;k<n;k++){
        C sum=0;
        for(int j=0;j<n;j++) sum+=line[j]*std::polar(1.0,-2*PI*double(j)*k/n);
        int mode=k<n/2?k:k-n;
        double wave=mode*2*PI/(n*h);
        spectrum[k]=curvature?-wave*wave*sum/double(n):(k==n/2?C(0):C(0,wave)*sum/double(n));
      }
      for(int j=0;j<n;j++){
        C sum=0;
        for(int k=0;k<n;k++) sum+=spectrum[k]*std::polar(1.0,2*PI*double(j)*k/n);
        out[block*g+cell+size_t(j)*stride]=sum;
      }
    }
  return out;
}

static double relative_error(const std::vector<C>& a,const std::vector<C>& b){
  double diff=0,scale=0;
  for(size_t i=0;i<a.size();i++){diff=std::max(diff,std::abs(a[i]-b[i]));scale=std::max(scale,std::abs(b[i]));}
  return diff/scale;
}

int main(){
  const int grids[][3]={{32,32,32},{32,36,40},{40,32,36},{36,40,32},{24,32,24},{24,24,24},{36,36,36},{40,40,40},{30,32,34},
                         {28,28,28},{44,48,28},{16,18,20},{22,26,30},{52,56,60},{64,16,48},{48,48,48},{38,42,50}};
  const int ns=2;
  const double spacing[3]={1.0,0.8,0.6};
  std::mt19937_64 rng(20261205);
  std::normal_distribution<double> normal;
  double worst=0;
  bool failed=false;
  for(auto& grid:grids){
    int nx=grid[0],ny=grid[1],nz=grid[2];
    size_t count=2*size_t(ns)*nx*ny*nz,bytes=count*sizeof(Z);
    std::vector<C> psi(count),base(count);
    for(auto& v:psi) v={normal(rng),normal(rng)};
    for(auto& v:base) v={normal(rng),normal(rng)};
    std::vector<double> occ(ns,1.0);
    std::vector<int> iq={1,2};
    State state(nx,ny,nz,ns,spacing,reinterpret_cast<const Z*>(psi.data()),occ.data(),iq.data());
    std::vector<C> first(count),second(count);
    for(int axis=0;axis<3;axis++){
      auto d1=reference(psi,nx,ny,nz,ns,axis,spacing[axis],false);
      auto d2=reference(psi,nx,ny,nz,ns,axis,spacing[axis],true);
      // Plain first and second derivatives.
      state.derivative(state.psi,axis,state.d1,state.d2);
      CUDA(cudaStreamSynchronize(state.stream));
      CUDA(cudaMemcpy(first.data(),state.d1,bytes,cudaMemcpyDeviceToHost));
      CUDA(cudaMemcpy(second.data(),state.d2,bytes,cudaMemcpyDeviceToHost));
      double e1=relative_error(first,d1),e2=relative_error(second,d2);
      // First derivative only.
      CUDA(cudaMemset(state.d1,0,bytes));
      CUDA(cudaDeviceSynchronize());
      state.derivative(state.psi,axis,state.d1);
      CUDA(cudaStreamSynchronize(state.stream));
      CUDA(cudaMemcpy(first.data(),state.d1,bytes,cudaMemcpyDeviceToHost));
      double e3=relative_error(first,d1);
      // Accumulating first derivative. hpsi accumulates only along Y and Z;
      // the 32-point and derivative_lanes kernels also support it along X.
      const int n=grid[axis];
      const bool accumulate=axis!=0||n==32||FusedSizeList::contains(n);
      double e4=0;
      if(accumulate){
        CUDA(cudaMemcpy(state.d1,base.data(),bytes,cudaMemcpyHostToDevice));
        CUDA(cudaDeviceSynchronize());  // Pageable copies can finish after cudaMemcpy returns.
        state.derivative<true>(state.psi,axis,state.d1);
        CUDA(cudaStreamSynchronize(state.stream));
        CUDA(cudaMemcpy(first.data(),state.d1,bytes,cudaMemcpyDeviceToHost));
        std::vector<C> expected(count);
        for(size_t i=0;i<count;i++) expected[i]=base[i]+d1[i];
        e4=relative_error(first,expected);
      }
      // In place, as hpsi uses for the coupled X term.
      CUDA(cudaMemcpy(state.coupled,psi.data(),bytes,cudaMemcpyHostToDevice));
      CUDA(cudaDeviceSynchronize());
      state.derivative(state.coupled,axis,state.coupled);
      CUDA(cudaStreamSynchronize(state.stream));
      CUDA(cudaMemcpy(first.data(),state.coupled,bytes,cudaMemcpyDeviceToHost));
      double e5=relative_error(first,d1);
      double e=std::max({e1,e2,e3,e4,e5});
      worst=std::max(worst,e);
      bool ok=e<=1e-12;
      failed|=!ok;
      char accumulated[16]="unused";
      if(accumulate) std::snprintf(accumulated,sizeof accumulated,"%.2e",e4);
      std::printf("%2dx%2dx%2d axis %d  d1 %.2e  d2 %.2e  d1-only %.2e  accumulate %-8s  in-place %.2e  %s\n",
                  nx,ny,nz,axis,e1,e2,e3,accumulated,e5,ok?"ok":"FAIL");
    }
  }
  std::printf("worst relative error %.3e: %s\n",worst,failed?"FAIL":"pass");
  return failed?1:0;
}
