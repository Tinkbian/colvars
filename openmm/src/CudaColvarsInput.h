#ifndef OPENMM_COLVARS_CUDA_INPUT_H
#define OPENMM_COLVARS_CUDA_INPUT_H

#include "openmm/common/ComputeContext.h"
#include <string>

namespace ColvarsPlugin {

// An adjacent PME mirror can start the gather before reducing derivatives.
// Only this evaluation's matching lambda derivative may be shared.
class CudaColvarsInput : public OpenMM::ComputeContext::ForcePostComputation {
public:
    virtual bool stageForMirror(int groups, const std::string& lambda,
                                const std::string& derivative) = 0;
    // True only for an eligible gather from this force evaluation.
    virtual bool getReducedDerivative(double& value) const = 0;
    virtual void receiveDerivative(double value) = 0;
};

}
#endif
