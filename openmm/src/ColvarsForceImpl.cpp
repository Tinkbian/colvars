#include "ColvarsForceImpl.h"
#include "ColvarsTABFIntegrator.h"
#include "colvarproxy_openmm.h"

#include "openmm/CustomExternalForce.h"
#include "openmm/internal/ContextImpl.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

#ifdef OPENMM_COLVARS_ENABLE_CUDA_KERNELS
#include <cuda.h>
#include "CudaColvarsInput.h"
#include "openmm/common/ComputeContext.h"
#include "openmm/common/ContextSelector.h"
#include "openmm/cuda/CudaContext.h"
#include "openmm/cuda/CudaPlatform.h"
#endif

using namespace OpenMM;
using namespace ColvarsPlugin;

#ifdef OPENMM_COLVARS_ENABLE_CUDA_KERNELS
namespace {

// Compact CUDA transport adapted from resident/src/CudaColvarsKernel.cpp.
// Keep the upstream proxy, its lambda derivative and the post-computation order.
const char* deferredColvarsForceSource = R"CUDA(
KERNEL void gatherColvarsInput(GLOBAL const real4* RESTRICT posq,
                               GLOBAL const real4* RESTRICT correction,
                               GLOBAL const int* RESTRICT selected,
                               GLOBAL const int4* RESTRICT offsets,
                               GLOBAL const mm_long* RESTRICT force,
                               GLOBAL double* RESTRICT data,
                               double4 a, double4 b, double4 c,
                               GLOBAL const mixed* RESTRICT derivs,
                               int rows, int stride, int column) {
    for (int i = GLOBAL_ID; i < NUM_SELECTED; i += GLOBAL_SIZE) {
        const int slot = selected[i];
        const real4 p = posq[slot];
        double x = (double) p.x, y = (double) p.y, z = (double) p.z;
#ifdef USE_MIXED_PRECISION
        const real4 q = correction[slot];
        x += (double) q.x;
        y += (double) q.y;
        z += (double) q.z;
#endif
        const int4 t = offsets[i];
        data[3*i  ] = x-a.x*t.x-b.x*t.y-c.x*t.z;
        data[3*i+1] = y-a.y*t.x-b.y*t.y-c.y*t.z;
        data[3*i+2] = z-a.z*t.x-b.z*t.y-c.z*t.z;
#ifdef COLVARS_READ_TOTALS
        for (int k = 0; k < 3; ++k)
            data[3*NUM_SELECTED+3*i+k] =
                (double) force[slot+k*PADDED_NUM_ATOMS] * (1.0/4294967296.0);
#endif
    }
    // Only the mirror requests the lambda column. All threads in a block
    // take the same branch. Leave the OpenMM derivative buffer untouched.
    if (rows > 0) {
        double sum = 0.0;
        for (int i = GLOBAL_ID; i < rows; i += GLOBAL_SIZE)
            sum += derivs[i*stride + column];
        __shared__ double partial[CV_BLOCK_SIZE];
        const int t = threadIdx.x;
        partial[t] = sum;
        for (int offset = CV_BLOCK_SIZE/2; offset > 0; offset >>= 1) {
            __syncthreads();
            if (t < offset)
                partial[t] += partial[t+offset];
        }
        if (t == 0)
            data[CV_PARTIAL_START + blockIdx.x] = partial[0];
    }
}

KERNEL void addColvarsForces(GLOBAL const real* RESTRICT bias,
                             GLOBAL const int* RESTRICT selected,
                             GLOBAL mm_long* RESTRICT force) {
    for (int i = GLOBAL_ID; i < NUM_SELECTED; i += GLOBAL_SIZE) {
        const int slot = selected[i];
        // Each distinct atom has exactly one entry, even for overlapping groups.
        for (int k = 0; k < 3; ++k)
            force[slot+k*PADDED_NUM_ATOMS] += (mm_long) (bias[3*i+k]*0x100000000);
    }
}
)CUDA";

// The context owns listeners. Do not retain a pointer to the force in a listener.
class ColvarsReorderListener final : public ComputeContext::ReorderListener {
public:
    explicit ColvarsReorderListener(const std::shared_ptr<bool>& dirty) : dirty_(dirty) {}
    void execute() override { *dirty_ = true; }
private:
    std::shared_ptr<bool> dirty_;
};

void checkTransfer(CUresult status, const char* operation) {
    if (status != CUDA_SUCCESS)
        throw OpenMMException(std::string("Colvars CUDA ")+operation+": "+CudaContext::getErrorString(status));
}

struct FreePinned {
    void operator()(void* ptr) const noexcept { cuMemFreeHost(ptr); }
};
using PinnedBuffer = std::unique_ptr<void, FreePinned>;

PinnedBuffer allocatePinned(size_t bytes) {
    void* ptr = nullptr;
    checkTransfer(cuMemAllocHost(&ptr, bytes), "allocating pinned transfer buffer");
    return PinnedBuffer(ptr);
}

class DeferredCudaColvarsComputation final : public CudaColvarsInput {
public:
    DeferredCudaColvarsComputation(ContextImpl& context, CudaContext& cuda,
                                   colvarproxy_openmm& proxy, const ColvarsForce& owner)
        : context_(context), cuda_(cuda), proxy_(proxy), owner_(owner),
          groupMask_(std::uint32_t{1} << static_cast<unsigned>(owner.getForceGroup())),
          ids_(*proxy.get_atom_ids()), readTotals_(proxy.total_forces_enabled()),
          dirty_(std::make_shared<bool>(true)) {
        const int m = static_cast<int>(ids_.size());
        if (!m) return; // Pure lambda dynamics has no atom groups.
        ContextSelector selector(cuda_);
        const int n = context.getSystem().getNumParticles();
        // Only selected entries are touched. Keep the original atom numbering
        // for the proxy cache and the unmodified CPU/Reference paths.
        positions_.resize(n);
        inverse_.resize(n, -1);
        for (int id : ids_) {
            if (id < 0 || id >= n || inverse_[id] != -1)
                throw OpenMMException("Invalid or duplicate Colvars atom index");
            inverse_[id] = 0;
        }
        slots_.resize(m);
        offsets_.resize(m);
        // Cap the partial count just as CudaContext::executeKernel caps its grid.
        // Single precision uses OpenMM's original float summation order.
        if (owner.getAlchemyEnabled() && cuda.getNumContexts() == 1 &&
            (cuda.getUseMixedPrecision() || cuda.getUseDoublePrecision()))
            blocks_ = std::min(64, cuda.getNumThreadBlocks());
        partialStart_ = (readTotals_ ? 6 : 3)*m;
        const int inputSize = partialStart_ + blocks_;
        input_ = allocatePinned(inputSize*sizeof(double));
        bias_ = allocatePinned(3*m*(cuda_.getUseDoublePrecision() ? sizeof(double) : sizeof(float)));

        deviceSlots_.initialize<int>(cuda_, m, "colvarsSlots");
        deviceOffsets_.initialize<mm_int4>(cuda_, m, "colvarsOffsets");
        deviceInput_.initialize<double>(cuda_, inputSize, "colvarsInput");
        deviceBias_.initialize(cuda_, 3*m, cuda_.getUseDoublePrecision() ? sizeof(double) : sizeof(float),
                               "colvarsBias");
        std::map<std::string, std::string> defs;
        defs["CV_BLOCK_SIZE"] = cuda_.intToString(blockSize);
        defs["CV_PARTIAL_START"] = cuda_.intToString(partialStart_);
        defs["NUM_SELECTED"] = cuda_.intToString(m);
        defs["PADDED_NUM_ATOMS"] = cuda_.intToString(cuda_.getPaddedNumAtoms());
        if (readTotals_) defs["COLVARS_READ_TOTALS"] = "1";
        ComputeProgram program = cuda_.compileProgram(deferredColvarsForceSource, defs);
        gather_ = program->createKernel("gatherColvarsInput");
        gather_->addArg(cuda_.getPosq());
        gather_->addArg(cuda_.getUseMixedPrecision() ? cuda_.getPosqCorrection() : cuda_.getPosq());
        gather_->addArg(deviceSlots_);
        gather_->addArg(deviceOffsets_);
        gather_->addArg(cuda_.getLongForceBuffer());
        gather_->addArg(deviceInput_);
        for (int i = 0; i < 3; ++i) gather_->addArg(mm_double4(0, 0, 0, 0));
        // Bind the derivative array lazily: OpenMM allocates it after force initialization.
        gather_->addArg(cuda_.getEnergyBuffer());
        for (int i = 0; i < 3; ++i) gather_->addArg(0);
        scatter_ = program->createKernel("addColvarsForces");
        scatter_->addArg(deviceBias_);
        scatter_->addArg(deviceSlots_);
        scatter_->addArg(cuda_.getLongForceBuffer());
        cuda_.addReorderListener(new ColvarsReorderListener(dirty_));
    }

    void resetInputs() {
        staged_ = false;
        ready_ = false;
        hasDerivative_ = false;
    }
    bool stageForMirror(int groups, const std::string& lambda, const std::string& derivative) override {
        if (!(static_cast<std::uint32_t>(groups) & groupMask_) || !owner_.getAlchemyEnabled() ||
            lambda != owner_.getLambdaParameterName() || derivative != owner_.getLambdaDerivativeParameterName())
            return false;
        if (blocks_ > 0) {
            const auto& names = cuda_.getEnergyParamDerivNames();
            const auto it = std::find(names.begin(), names.end(), lambda);
            auto& buffer = cuda_.getEnergyParamDerivBuffer();
            if (it != names.end() && buffer.isInitialized() && buffer.getElementSize() == sizeof(double) &&
                buffer.getSize() > 0 && buffer.getSize() % names.size() == 0 &&
                buffer.getSize() <= static_cast<size_t>(std::numeric_limits<int>::max()-blocks_*blockSize)) {
                stageInputs(static_cast<int>(buffer.getSize()/names.size()),
                            static_cast<int>(names.size()), static_cast<int>(it-names.begin()));
                waitForInput();
                // Finish the fixed-order block sum on the host, then include
                // OpenMM's host terms exactly once (e.g. long range corrections).
                const double* partial = static_cast<const double*>(input_.get()) + partialStart_;
                double sum = 0.0;
                for (int i = 0; i < blocks_; ++i) sum += partial[i];
                const auto& host = cuda_.getEnergyParamDerivWorkspace();
                const auto term = host.find(lambda);
                receiveDerivative(sum + (term == host.end() ? 0.0 : term->second));
                return true;
            }
        }
        stageInputs();
        return true;
    }
    bool getReducedDerivative(double& value) const override {
        if (!hasDerivative_) return false;
        value = derivative_;
        return true;
    }
    void receiveDerivative(double value) override {
        derivative_ = value;
        hasDerivative_ = true;
    }

    void waitForInput() {
        checkTransfer(cuStreamSynchronize(cuda_.getCurrentStream()), "waiting for selected atoms");
        ready_ = true;
    }
    void stageInputs(int rows = 0, int stride = 0, int column = 0) {
        // Force kernels, gather, and the pinned download share the current
        // stream. On the fast path only the consumer needs to synchronize.
        if (!rows) cuda_.flushQueue();
        if (ids_ != *proxy_.get_atom_ids() || readTotals_ != proxy_.total_forces_enabled())
            throw OpenMMException("Colvars selection changed; reinitialize the Context");
        const int m = static_cast<int>(ids_.size());
        staged_ = true;
        if (!m) return;

        ContextSelector selector(cuda_);
        updateMapping();
        Vec3 a, b, c;
        cuda_.getPeriodicBoxVectors(a, b, c);
        gather_->setArg(6, mm_double4(a[0], a[1], a[2], 0));
        gather_->setArg(7, mm_double4(b[0], b[1], b[2], 0));
        gather_->setArg(8, mm_double4(c[0], c[1], c[2], 0));
        if (rows) gather_->setArg(9, cuda_.getEnergyParamDerivBuffer());
        gather_->setArg(10, rows);
        gather_->setArg(11, stride);
        gather_->setArg(12, column);
        if (rows) gather_->execute(blocks_*blockSize, blockSize);
        else gather_->execute(m);
        deviceInput_.download(input_.get(), false);
    }

    double computeForceAndEnergy(bool includeForces, bool includeEnergy, int groups) override {
        (void) includeEnergy;
        if (!(static_cast<std::uint32_t>(groups) & groupMask_)) return 0.0;
        // OpenMM retries a force evaluation when a neighbor list overflows.
        // Do not cache, count, or advance lambda on the discarded attempt.
        if (!cuda_.getForcesValid()) {
            resetInputs();
            if (std::getenv("OPENMM_COLVARS_LOG_RETRIES"))
                std::fprintf(stderr, "Colvars: skipped invalid CUDA force evaluation at step %lld\n",
                             static_cast<long long>(context_.getStepCount()));
            return 0.0;
        }
        if (!staged_) stageInputs();
        const double* derivative = hasDerivative_ ? &derivative_ : nullptr;
        const int m = static_cast<int>(ids_.size());
        if (!m) {
            resetInputs();
            return proxy_.calculate(context_, positions_, nullptr, derivative);
        }
        ContextSelector selector(cuda_);
        double* data = static_cast<double*>(input_.get());
        if (!ready_) waitForInput();
        resetInputs();
        for (int i = 0; i < m; ++i)
            positions_[ids_[i]] = Vec3(data[3*i], data[3*i+1], data[3*i+2]);
        const double energy = proxy_.calculate(context_, positions_,
                                               readTotals_ ? data+3*m : nullptr, derivative);
        if (includeForces) {
            // Match the legacy float conversion in mixed and single precision.
            if (cuda_.getUseDoublePrecision()) uploadBias(static_cast<double*>(bias_.get()));
            else uploadBias(static_cast<float*>(bias_.get()));
            scatter_->execute(m);
        }
        return energy;
    }

private:
    void updateMapping() {
        const bool dirty = *dirty_;
        if (dirty) {
            const auto& order = cuda_.getAtomIndex();
            for (int slot = 0; slot < cuda_.getNumAtoms(); ++slot) inverse_[order[slot]] = slot;
            for (size_t i = 0; i < ids_.size(); ++i) slots_[i] = inverse_[ids_[i]];
            deviceSlots_.upload(slots_);
        }
        // setPositions can clear offsets without triggering a reorder.
        bool changed = dirty;
        const auto& cells = cuda_.getPosCellOffsets();
        for (size_t i = 0; i < slots_.size(); ++i) {
            const auto& next = cells[slots_[i]];
            auto& old = offsets_[i];
            if (dirty || old.x != next.x || old.y != next.y || old.z != next.z) {
                old = next;
                changed = true;
            }
        }
        if (changed) deviceOffsets_.upload(offsets_);
        *dirty_ = false;
    }

    template<class T> void uploadBias(T* values) {
        const auto& bias = *proxy_.get_atom_applied_forces();
        for (size_t i = 0; i < ids_.size(); ++i) {
            values[3*i]   = static_cast<T>(bias[i].x);
            values[3*i+1] = static_cast<T>(bias[i].y);
            values[3*i+2] = static_cast<T>(bias[i].z);
        }
        // Scatter runs on the same stream, and the next gather is fenced
        // before the host can write to this pinned buffer again.
        deviceBias_.upload(values, false);
    }

    ContextImpl& context_;
    CudaContext& cuda_;
    colvarproxy_openmm& proxy_;
    const ColvarsForce& owner_;
    static constexpr int blockSize = 128;
    int blocks_ = 0, partialStart_ = 0;
    bool staged_ = false;
    bool ready_ = false;
    bool hasDerivative_ = false;
    double derivative_ = 0.;
    const std::uint32_t groupMask_;
    const std::vector<int> ids_;
    const bool readTotals_;
    std::shared_ptr<bool> dirty_;
    std::vector<int> slots_, inverse_;
    std::vector<mm_int4> offsets_;
    std::vector<Vec3> positions_;
    PinnedBuffer input_, bias_;
    ComputeArray deviceSlots_, deviceOffsets_, deviceInput_, deviceBias_;
    ComputeKernel gather_, scatter_;
};

class KeepDeferredColvarsLast final : public ComputeContext::ForcePreComputation {
public:
    KeepDeferredColvarsLast(ComputeContext& context,
                            DeferredCudaColvarsComputation* colvars)
        : context_(context), colvars_(colvars)
    {
    }

    void computeForceAndEnergy(bool includeForces,
                               bool includeEnergy,
                               int groups) override
    {
        (void) includeForces;
        (void) includeEnergy;
        (void) groups;
        colvars_->resetInputs();
        auto& computations = context_.getPostComputations();
        const auto found = std::find(computations.begin(), computations.end(), colvars_);
        if (found != computations.end() && found + 1 != computations.end()) {
            computations.erase(found);
            computations.push_back(colvars_);
        }
    }

private:
    ComputeContext& context_;
    DeferredCudaColvarsComputation* colvars_;
};

} // namespace
#endif

ColvarsForceImpl::ColvarsForceImpl(const ColvarsForce& owner)
    : CustomCPPForceImpl(owner),
      owner_(owner),
      usesDeferredCudaComputation_(false)
{
}

namespace {

bool isOwnerLastForce(const System& system, const Force& owner)
{
    const int numForces = system.getNumForces();
    return numForces > 0 && &system.getForce(numForces - 1) == &owner;
}

bool isSafeAfterColvarsForTotalForces(const Force& force)
{
    const auto* external = dynamic_cast<const CustomExternalForce*>(&force);
    return external != nullptr && external->getEnergyFunction() == "0";
}

bool hasOnlySafeForcesAfterOwner(const System& system, const Force& owner)
{
    bool afterOwner = false;
    for (int forceIndex = 0; forceIndex < system.getNumForces(); ++forceIndex) {
        const Force& force = system.getForce(forceIndex);
        if (&force == &owner) {
            afterOwner = true;
            continue;
        }
        if (afterOwner && !isSafeAfterColvarsForTotalForces(force)) {
            return false;
        }
    }
    return afterOwner;
}

void validateTotalForceOrdering(const ContextImpl& context,
                                const ColvarsForce& owner,
                                const colvarproxy_openmm& proxy)
{
    if (!proxy.total_forces_enabled() || isOwnerLastForce(context.getSystem(), owner) ||
        hasOnlySafeForcesAfterOwner(context.getSystem(), owner)) {
        return;
    }
    throw OpenMMException(
        "Colvars configurations that request total forces, such as ABF/eABF, "
        "require ColvarsForce to execute after every physical Force on Reference "
        "and CPU platforms so the current OpenMM force buffer is complete.");
}

void validateTotalForceConfiguration(ContextImpl& context,
                                     const ColvarsForce& owner,
                                     const colvarproxy_openmm& proxy,
                                     bool usesDeferredCudaComputation)
{
    if (!proxy.total_forces_enabled()) {
        return;
    }

    int colvarsForces = 0;
    for (int forceIndex = 0; forceIndex < context.getSystem().getNumForces(); ++forceIndex) {
        if (dynamic_cast<const ColvarsForce*>(&context.getSystem().getForce(forceIndex)) != nullptr) {
            ++colvarsForces;
        }
    }
    if (colvarsForces > 1) {
        throw OpenMMException(
            "A System containing a Colvars configuration that requests total forces "
            "may contain only one ColvarsForce. Put multiple Colvars biases in one configuration.");
    }

    const std::string platformName = context.getPlatform().getName();
    if (usesDeferredCudaComputation) {
        return;
    }
    if (platformName != "Reference" && platformName != "CPU") {
        throw OpenMMException(
            "Colvars total-force sampling is unsupported on platform \"" + platformName +
            "\" because the completed force buffer is unavailable. Use Reference or CPU, "
            "or build with OPENMM_COLVARS_ENABLE_CUDA_KERNELS=ON and use CUDA.");
    }
    validateTotalForceOrdering(context, owner, proxy);
}

void validateNonDeferredForceGroup(const ColvarsForce& owner)
{
    if (owner.getForceGroup() == 31) {
        throw OpenMMException(
            "ColvarsForce group 31 is unsupported on the non-deferred CustomCPPForce path "
            "because this OpenMM dependency uses a signed force-group shift. Use group 0-30, "
            "or use a deferred CUDA build.");
    }
}

} // namespace

const ColvarsForce& ColvarsForceImpl::getOwner() const
{
    return owner_;
}

void ColvarsForceImpl::initialize(ContextImpl& context)
{
    const auto* tabf = dynamic_cast<const ColvarsTABFIntegrator*>(&context.getIntegrator());
    usesTabfIntegrator_ = tabf != nullptr;
    if (tabf && (!owner_.getTabfEnabled() || tabf->getAlphaVariableName() != owner_.getTabfAlphaParameterName() ||
                 tabf->getAlphaDerivativeVariableName() != owner_.getTabfAlphaDerivativeParameterName()))
        throw OpenMMException("ColvarsForce TABF settings must match the TABF integrator and its variable names");
#ifdef OPENMM_COLVARS_ENABLE_CUDA_KERNELS
    if (context.getPlatform().getName() == "CUDA") {
        auto* data =
            reinterpret_cast<CudaPlatform::PlatformData*>(context.getPlatformData());
        if (data == nullptr || data->contexts.size() != 1) {
            throw OpenMMException(
                "CUDA ColvarsForce currently supports a single CUDA context only");
        }
        proxy_ = std::make_unique<colvarproxy_openmm>(owner_, context.getSystem());
        validateTotalForceConfiguration(context, owner_, *proxy_, true);
        CudaContext& computeContext = *data->contexts[0];
        auto* deferred =
            new DeferredCudaColvarsComputation(context, computeContext, *proxy_, owner_);
        computeContext.addPostComputation(deferred);
        computeContext.addPreComputation(
            new KeepDeferredColvarsLast(computeContext, deferred));
        usesDeferredCudaComputation_ = true;
        return;
    }
#endif
    validateNonDeferredForceGroup(owner_);
    CustomCPPForceImpl::initialize(context);
    proxy_ = std::make_unique<colvarproxy_openmm>(owner_, context.getSystem());
    validateTotalForceConfiguration(context, owner_, *proxy_, false);
}

double ColvarsForceImpl::calcForcesAndEnergy(ContextImpl& context,
                                             bool includeForces,
                                             bool includeEnergy,
                                             int groups)
{
    if (usesDeferredCudaComputation_) {
        return 0.0;
    }
    return CustomCPPForceImpl::calcForcesAndEnergy(
        context, includeForces, includeEnergy, groups);
}

double ColvarsForceImpl::computeForce(ContextImpl& context,
                                      const std::vector<Vec3>& positions,
                                      std::vector<Vec3>& forces)
{
    std::fill(forces.begin(), forces.end(), Vec3());
    if (proxy_ == nullptr) {
        proxy_ = std::make_unique<colvarproxy_openmm>(owner_, context.getSystem());
    }

    const double energy = proxy_->calculate(context, positions);
    proxy_->addForcesToOpenMM(forces);
    return energy;
}

std::map<std::string, double> ColvarsForceImpl::getDefaultParameters()
{
    std::map<std::string, double> parameters;
    if (usesTabfIntegrator_) parameters[ColvarsTABFIntegrator::derivativeParameterName()] = 0.0;
    if (owner_.getAlchemyEnabled()) {
        parameters[owner_.getLambdaParameterName()] = 0.0;
        parameters[owner_.getLambdaDerivativeParameterName()] = 0.0;
    }
    return parameters;
}
