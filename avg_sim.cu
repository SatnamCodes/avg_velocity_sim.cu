#include<thrust/random.h>
#include <thrust/device_vector.h>
#include <thrust/transform.h>
#include<thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/functional.h>
#include <thrust/count.h>
#include <iostream>
#include <thrust/extrema.h>
#include <cmath>
struct randomint{
    float scale;
    __host__ __device__ 
    randomint(float s = 1e6f):scale(s){}
    __host__ __device__
    float operator()(const unsigned int n) const{
        thrust::default_random_engine rng(12345);
        rng.discard(n*10); // spread sequences
        thrust::normal_distribution <float> dist(0.0f,1.0f);

        return dist(rng)*scale;
    }
};

struct is_positive{
    __host__ __device__
    bool operator()(float x) const{return x>0;}
};
struct is_negative{
    __host__ __device__
    bool operator()(float x) const{return x<0;}
};

int main(void){
    const int N = 10000000;
    thrust::device_vector<float> electrons(N);
    thrust::counting_iterator<unsigned int> index_sequence_begin(0);
    thrust::transform(
        index_sequence_begin,index_sequence_begin + N,electrons.begin(),randomint(1e6f));
    
    float sum = thrust::reduce(electrons.begin(),electrons.end(),0.0f,thrust::plus<float>());
    
    float max_val = *thrust::max_element(electrons.begin(),electrons.end());
    float min_val = *thrust::min_element(electrons.begin(),electrons.end());

    float avg_vel = sum/electrons.size();
    
    float rel_err = std::abs(avg_vel)/1e6f;

    int pos = thrust::count_if(electrons.begin(),electrons.end(),is_positive());
    int neg = thrust::count_if(electrons.begin(),electrons.end(),is_negative());

    std::cout<<"Average Velocity: "<<avg_vel<<std::endl;
    std::cout<<"Relative Error: "<<rel_err<<std::endl;
    std::cout<<"Particles with Positive Velocity: "<<pos<<std::endl;
    std::cout<<"Particles with Negative Velocity: "<<neg<<std::endl;
    std::cout<<"Maximum Velocity: "<<max_val<<std::endl;
    std::cout<<"Minimum Velocity: "<<min_val<<std::endl;
    std::cout << "Imbalance (pos - neg): " << pos - neg << std::endl;





}

