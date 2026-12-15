#include "refiner.hpp"
#include <cmath>
#include <fstream>
#include <iostream>

int main(int argc,char** argv) {
    try {
        if (argc<4) throw std::runtime_error("usage: smoke model mask input...");
        Refiner r0(argv[1],std::stoi(argv[2]));
        for (int i=3;i<argc;++i) {
            Refiner::Inputs input;
            std::ifstream stream(argv[i],std::ios::binary);
            if(!stream.read(reinterpret_cast<char*>(input.data()),sizeof(input)))
                throw std::runtime_error("Cannot read input");
            Refiner::Box result{};
            for(int warmup=0;warmup<3;++warmup) {
                Refiner::Timing unused;
                result=r0.run(input,unused);
            }
            Refiner::Timing total;
            for(int attempt=0;attempt<20;++attempt) {
                const auto repeated=r0.run(input,total);
                if(repeated!=result) throw std::runtime_error("repeat output differs");
            }
            std::cout << argv[i];
            for (float value : result) {
                if (!std::isfinite(value)) throw std::runtime_error("nonfinite R0 displacement");
                std::cout << ',' << value;
            }
            std::cout << ',' << total.input_ms/20 << ',' << total.run_ms/20 << ',' << total.output_ms/20 << '\n' << std::flush;
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
