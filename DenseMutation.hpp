#include <SuperNova>

#include <chrono>
#include <iostream>
#include <latch>
#include <source_location>
#include <string_view>
#include <thread>

namespace DenseMutationKit
{
    namespace sn = BidirectionalInMemGraph;
    namespace gmi = sn::GMI;
    namespace dense = gmi::Dense;
    using Schema = sn::SchemaDefinition;
    using Column = sn::MacroColumnOfAPC;
    using Status = dense::MutationStatus;
    using Access = dense::PassAccess;
    using Submitted = dense::PassStatus;
    constexpr auto F32 = Schema::DataTypeOfMacroColumn::FLOAT32_T;
    constexpr auto W = Column::WEIGHT_SLOT;
    constexpr auto O = Column::EXTRA_SLOT;

    void Check(bool condition, std::source_location where = std::source_location::current())
    {
        if (!condition) throw std::runtime_error(std::string("Dense mutation check failed: ") +
            where.function_name() + " at " + where.file_name() + ":" + std::to_string(where.line()));
    }

    template<class Error = std::invalid_argument, class Work>
    void Reject(Work work, std::source_location where = std::source_location::current())
    {
        try { work(); }
        catch (const Error&) { return; }
        throw std::runtime_error(std::string("Expected Dense operation to reject: ") +
            where.function_name() + " at " + where.file_name() + ":" + std::to_string(where.line()));
    }

    // Flush every progress line so it is visible before the test finishes.
    template<class... Values>
    void Report(const Values&... values)
    {
        std::cout << "    ";
        (std::cout << ... << values) << std::endl;
    }

    Schema::RegionSchemaRecord Region(Column column, uint32_t elements, uint32_t owner)
    {
        Schema::RegionSchemaRecord region{};
        region.Region = column;
        region.Dtype = F32;
        region.Protocol = Schema::SchemaProtocols::PRIVATE_REGION;
        region.Flags = Schema::SchemaFlags::NONE;
        region.ModelInstance = owner;
        region.MatrixHeight = 1;
        region.MatrixWidth = elements;
        Check(Schema::SealDesiredSchema(region, 0));
        return region;
    }

    struct Fixture
    {
        std::shared_ptr<sn::APCFinilizer> Fabric = std::make_shared<sn::APCFinilizer>();
        std::array<sn::AdaptivePackedCellContainer, 6> APCs;
        dense::DenseMutationConfig Config;

        explicit Fixture(const std::filesystem::path& backing = {})
        {
            constexpr auto parameter = dense::TensorRole::Parameter;
            dense::DenseModelDynamics ir;
            ir.TopologyFingerPrint = std::string(64, 'a');
            ir.Tensors = {
                {"first.weight", parameter, F32, 0, {3, 2},
                    {{0, W, 0, 0, 4}, {1, W, 4, 0, 1}, {2, W, 5, 0, 1}}},
                {"second.weight", parameter, F32, 1, {2, 3},
                    {{0, W, 0, 0, 3}, {0, W, 3, 4, 3}}},
                {"second.state", dense::TensorRole::Buffer, F32, 1, {2}, {{0, O, 0, 0, 2}}}
            };
            ir.Graph = dense::OperatorGraph{{
                {dense::OperatorKind::Linear, 0, 0},
                {dense::OperatorKind::ReLU, 1},
                {dense::OperatorKind::Linear, 2, 1}
            }, 3};
            gmi::BuildModelDescriptionIndivisually model{};
            model.Instance = 1;
            model.Model = gmi::ModelRepresentation::DENSE_TENSOR_STATE;
            model.StructuralADaptationAllowed = true;
            model.Layers = {{0, 4, {{0}, {1}, {2}}}, {2, 3, {{3}}}};
            model.Configuration = ir.Encode();
            gmi::ModelIRBuildStorage storage;
            Check(storage.Build({&model, 1}, APCs.size()));
            sn::CoreOfFabricCoordinator::FabricInitConf init{};
            init.ModelDescription = storage.View();
            init.SegmentPoolPath = backing;
            Schema::FabricRegionConfig regions{};
            regions.ActiveRegionMask = sn::ADS::RegionBit(W) | sn::ADS::RegionBit(O);
            regions.BatchCapacity = 1;
            Check(Fabric->InitializeFabric(APCs.size(), sn::MINIMUM_APC_CELL_COUNT, regions, 1, init));
            const std::array weights{
                std::vector<float>{1, 2, 3, 4}, std::vector<float>{5}, std::vector<float>{6},
                std::vector<float>{7, 8, 9, 90, 10, 11, 12, 120}, std::vector<float>{13, 14},
                std::vector<float>{15, 16}
            };
            for (uint32_t slot = 0; slot < APCs.size(); ++slot)
            {
                Schema::RegionSchemaTable row{};
                Schema::MakeDisabledSchemaTable(row);
                const uint32_t model_instance = slot < 4 ? 1 : 0;
                row[static_cast<size_t>(W)] = Region(W, weights[slot].size(), model_instance);
                row[static_cast<size_t>(O)] = Region(O, 2, model_instance);
                Check(Fabric->CreateAPC(APCs[slot], row));
                Check(APCs[slot].GetThisSlotIdx() == slot);
                auto weight = Fabric->PinNumericRegion<float>(slot, W, 0, APCs[slot].GetAPCCache()->CurrentGeneration_);
                auto state = Fabric->PinNumericRegion<float>(slot, O, 0, APCs[slot].GetAPCCache()->CurrentGeneration_);
                Check(weight.RawSpan() && state.RawSpan());
                std::ranges::copy(weights[slot], weight.RawSpan()->begin());
                (*state.RawSpan())[0] = static_cast<float>(slot + 1);
            }
            auto apc = [&](uint32_t slot) { return gmi::ModelAPC{slot, APCs[slot].GetAPCCache()->CurrentGeneration_}; };
            const std::vector<dense::APCMatrixTile> split{
                {1, W, 0, 0, 0, 1, 1, 1}, {2, W, 0, 0, 1, 1, 1, 1}
            };
            Config.Blocks = {
                {11, {101, 102}, {apc(0)}, {{0, false, {1, 2}, {{0, W, 0, 0, 0, 2, 2, 2}}, {}}}},
                {12, {103}, {apc(1), apc(2)}, {{0, false, {1, 2}, split, {}}, {1, false, {101, 102}, split, {}}}},
                {13, {201, 202}, {apc(3)}, {{1, false, {101, 102, 103, 104, 105}, {{3, W, 0, 0, 0, 2, 4, 4}}, {}}}},
                {14, {104}, {apc(4)}, {{0, false, {1, 2}, {{4, W, 0, 0, 0, 1, 2, 2}}, {}}}},
                {15, {105}, {apc(5)}, {{0, false, {1, 2}, {{5, W, 0, 0, 0, 1, 2, 2}}, {}}}}
            };
            for (auto& block : Config.Blocks)
                for (auto& placement : block.Placements) placement.Initialized = true;
            Config.Layers = {{11, 12}, {13}};
            Config.MaxDeviceSegments = 6;
        }
    };

    size_t RegionIndex(const dense::DensePass& pass, uint32_t slot)
    {
        const auto found = std::ranges::find_if(pass.Regions, [slot](const auto& region)
            { return region.APC.Slot == slot && region.Region == W; });
        Check(found != pass.Regions.end());
        return static_cast<size_t>(found - pass.Regions.begin());
    }

    std::vector<float> Weights(const dense::DenseMutationImage& image,
                               const gmi::Dense::ModelSnapshot& layout, uint32_t tensor)
    {
        const auto& desc = layout.DenseIR.Tensors[tensor];
        std::vector<float> result(desc.Shape[0] * desc.Shape[1]);
        for (const auto& binding : desc.Bindings)
        {
            const auto slot = layout.Assignments[desc.LayerIndex][binding.APCIndex].Slot;
            const auto entry = std::ranges::find_if(image.Regions, [&](const auto& region)
                { return region.APC.Slot == slot && region.Region == binding.Column; });
            Check(entry != image.Regions.end());
            std::memcpy(result.data() + binding.TensorOffset, entry->Bytes.data() + binding.APCOffset * sizeof(float),
                        binding.ElementCount * sizeof(float));
        }
        return result;
    }

    // A minimal reference evaluator used in both backend tests.
    struct EvaluateSecond
    {
        const dense::DenseSegment* Segments{};
        size_t Count{};
        float* Out{};

        void operator()() const
        {
            float sum = 0;
            for (size_t i = 0; i < Count; ++i)
            {
                const auto& piece = Segments[i];
                if (piece.Tensor != 1 || piece.FirstRow != 0) continue;
                const auto* data = static_cast<const float*>(piece.Data);
                for (uint32_t col = 0; col < piece.Columns; ++col)
                    sum += data[col] * static_cast<float>(piece.FirstColumn + col + 1);
            }
            *Out = sum;
        }
    };

    const void* Pass(dense::DenseMutationEngine& engine, bool write = false, float* answer = nullptr)
    {
        const auto access = write ? Access::Write : Access::Read;
        const void* physical = nullptr;
        const auto revision = engine.Model()->StructureRevision;
#if defined(SN_ACPP_ENABLED)
        if (engine.UseGPU())
        {
            Check(engine.SubmitGPU(revision, access,
                [&](sycl::queue& queue, const dense::DensePass& pass, dense::DenseMutationEngine::DevicePlan plan)
                {
                    Check(plan.Revision == pass.model.StructureRevision && plan.count == pass.Segments.size());
                    const auto index = RegionIndex(pass, 2);
                    physical = pass.Regions[index].Data;
                    if (write)
                    {
                        auto* target = static_cast<float*>(pass.WriteRegion(index));
                        return queue.single_task([=] { *target = 60; });
                    }
                    if (answer)
                    {
                        auto* out = sycl::malloc_device<float>(1, queue);
                        Check(out != nullptr);
                        queue.single_task(EvaluateSecond{plan.Data, plan.count, out});
                        auto result = queue.memcpy(answer, out, sizeof(float));
                        result.wait_and_throw();
                        sycl::free(out, queue);
                        return result;
                    }
                    return queue.single_task([] {});
                }) == Submitted::Submitted);
            return physical;
        }
#endif
        Check(engine.ExecuteCPU(revision, access, [&](const dense::DensePass& pass)
        {
            const auto index = RegionIndex(pass, 2);
            physical = pass.Regions[index].Data;
            if (write)
            {
                Reject([&] { (void)pass.WriteRegion(pass.Regions.size()); });
                *static_cast<float*>(pass.WriteRegion(index)) = 60;
            }
            else
            {
                Reject([&] { (void)pass.WriteRegion(index); });
            }
            if (answer) EvaluateSecond{pass.Segments.data(), pass.Segments.size(), answer}();
        }) == Submitted::Submitted);
        return physical;
    }

    void Advance(dense::DenseMutationEngine& engine)
    {
        for (unsigned attempt = 0; attempt < 2500; ++attempt)
        {
            const auto status = engine.Advance();
            if (status == Status::Published) return;
            Check(status == Status::WaitingForDevice);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        throw std::runtime_error("Dense device descriptor did not become ready.");
    }

    void Mutate(dense::DenseMutationEngine& engine, std::vector<dense::BlockEdit> edits)
    {
        const auto now = engine.LastPass();
        Check(engine.Prepare({engine.Model()->StructureRevision, now + 3, now + 5, std::move(edits)}) ==
              Status::Prepared);
        Pass(engine);
        Pass(engine);
        Advance(engine);
    }

    void RunBias()
    {
        constexpr auto bias = Column::BIAS_SLOT;
        auto fabric = std::make_shared<sn::APCFinilizer>();
        dense::DenseModelDynamics ir;
        ir.TopologyFingerPrint = std::string(64, 'b');
        ir.Tensors = {
            {"weight", dense::TensorRole::Parameter, F32, 0, {1, 1}, {{0, W, 0, 0, 1}}},
            {"bias", dense::TensorRole::Parameter, F32, 0, {1}, {{0, bias, 0, 0, 1}}}
        };
        ir.Graph = dense::OperatorGraph{{{dense::OperatorKind::Linear, 0, 0, 1}}, 1};
        gmi::BuildModelDescriptionIndivisually model{};
        model.Instance = 1;
        model.Model = gmi::ModelRepresentation::DENSE_TENSOR_STATE;
        model.StructuralADaptationAllowed = true;
        model.Layers = {{0, 2, {{0}}}};
        model.Configuration = ir.Encode();
        model.StructureRevision = uint64_t{UINT32_MAX} + 9;
        gmi::ModelIRBuildStorage storage;
        Check(storage.Build({&model, 1}, 2));
        sn::CoreOfFabricCoordinator::FabricInitConf init{};
        init.ModelDescription = storage.View();
        Schema::FabricRegionConfig regions{};
        regions.ActiveRegionMask = sn::ADS::RegionBit(W) | sn::ADS::RegionBit(bias);
        regions.BatchCapacity = 1;
        Check(fabric->InitializeFabric(2, sn::MINIMUM_APC_CELL_COUNT, regions, 1, init));
        dense::DenseMutationConfig config;
        config.Layers = {{1}};
        config.MaxDeviceSegments = 4;
        for (uint32_t slot = 0; slot < 2; ++slot)
        {
            Schema::RegionSchemaTable row{};
            Schema::MakeDisabledSchemaTable(row);
            const auto owner = slot == 0 ? 1u : 0u;
            row[static_cast<size_t>(W)] = Region(W, 1, owner);
            row[static_cast<size_t>(bias)] = Region(bias, 1, owner);
            sn::AdaptivePackedCellContainer apc;
            Check(fabric->CreateAPC(apc, row));
            const auto generation = apc.GetAPCCache()->CurrentGeneration_;
            auto value = fabric->PinNumericRegion<float>(slot, bias, 0, generation);
            Check(value.RawSpan().has_value());
            (*value.RawSpan())[0] = static_cast<float>(7 + slot);
            config.Blocks.push_back({slot + 1, {slot + 21}, {{slot, generation}},
                {{0, true, {1}, {{slot, W, 0, 0, 0, 1, 1, 1}}, {{slot, bias, 0, 0, 0, 1, 1, 1}}}}});
        }
        dense::DenseMutationEngine engine(fabric, 1, std::move(config));
        Report("Backend: ", engine.UseGPU() ? "GPU" : "CPU");
        Check(engine.Prepare({engine.Model()->StructureRevision, 3, 4, {{2, 0, 1}}}) == Status::Prepared);
        for (unsigned pass = 0; pass < 2; ++pass)
        {
#if defined(SN_ACPP_ENABLED)
            if (engine.UseGPU())
            {
                Check(engine.SubmitGPU(engine.Model()->StructureRevision, Access::Read,
                    [](sycl::queue& queue, const auto&, auto) { return queue.single_task([] {}); }) ==
                    Submitted::Submitted);
                continue;
            }
#endif
            Check(engine.ExecuteCPU(engine.Model()->StructureRevision, Access::Read,
                  [](const auto&) {}) == Submitted::Submitted);
        }
        Advance(engine);
        const auto snapshot = engine.Model();
        const auto& grown = snapshot->DenseIR.Tensors[1];
        Check(snapshot->StructureRevision == model.StructureRevision + 1);
        Check(grown.Shape == std::vector<uint32_t>({2}) && grown.Bindings.size() == 2);
        const auto image = engine.Capture();
        auto second = std::ranges::find_if(image.Regions, [&](const auto& region)
            { return region.APC.Slot == 1 && region.Region == bias; });
        Check(second != image.Regions.end());
        float value;
        std::memcpy(&value, second->Bytes.data(), sizeof(value));
        Check(value == 8);
        Report("Bias width: 1 -> ", grown.Shape[0], "; bindings: ", grown.Bindings.size(),
            "; reserve bias: ", value);
        Report("64-bit revision: ", model.StructureRevision, " -> ", snapshot->StructureRevision);
    }

    void Run()
    {
        Fixture fixture;
        auto bad_config = fixture.Config;
        ++bad_config.Blocks[2].APCs[0].Generation;
        Reject([&] { dense::DenseMutationEngine bad(fixture.Fabric, 1, bad_config); });

        dense::DenseMutationImage image;
        {
            dense::DenseMutationEngine engine(fixture.Fabric, 1, fixture.Config);
            Report("Backend: ", engine.UseGPU() ? "GPU" : "CPU", "; initial revision: ", engine.Model()->StructureRevision);
            Reject([&] { dense::DenseMutationEngine duplicate(fixture.Fabric, 1, fixture.Config); });
            Check(!fixture.APCs[4].Retire());
            Check(!fixture.Fabric->PinNumericRegion<float>(0, W, 0,
                  fixture.APCs[0].GetAPCCache()->CurrentGeneration_).IsValid());
            Check(!fixture.Fabric->DetachFabric().Slab_);
            Check(!fixture.Fabric->FlushNumericalBacking());
            Check(bool(fixture.Fabric->ExecutionGate().TryEpoch()));
            Report("APC generation, exclusive ownership and storage protections verified.");
            auto old = engine.Model();
            const auto rev = old->StructureRevision;
            Check(engine.Prepare({rev, 2, 4, {{12, 1, 1}}}) == Status::Invalid);
            Check(engine.Prepare({rev, 3, 4, {{11, 1, 0}}}) == Status::Invalid);
            Check(engine.Prepare({rev, 3, 4, {{15, 0, 2}}}) == Status::Invalid);
            Check(engine.Prepare({rev, 3, 4, {{12, 1, 1}}}) == Status::Prepared);
            Check(engine.Advance() == Status::TooEarly);
            Check(engine.Prepare({rev, 3, 4, {{12, 1, 1}}}) == Status::Busy);
            Check(engine.Cancel());
            Check(engine.Advance() == Status::Idle);
            Report("Invalid edits, early publication, pending-plan rejection and cancellation verified.");
            Check(engine.Prepare({rev, 3, 5, {{12, 1, 1}}}) == Status::Prepared);
            float before = 0;
            const auto* address = Pass(engine, false, &before);
            Check(before == 50);
            Check(Pass(engine, true) == address);
            Advance(engine);
            float after = 0;
            Check(Pass(engine, false, &after) == address);
            Check(after == 23);
            Check(engine.Model()->StructureRevision == rev + 1 &&
                  old->DenseIR.Tensors[0].Shape == std::vector<uint32_t>({3, 2}));
            const auto visible = sn::ModelRuntime(fixture.Fabric.get()).InspectDenseModel(1);
            Check(visible.StructureRevision == rev + 1 && visible.Assignments[1].size() == 3);
            Check(engine.Prepare({rev, 7, 9, {{12, 0, 1}}}) == Status::Stale);
            auto saved = engine.Capture();
            Check(saved.ParameterEpoch == 1 && saved.LastPass == 3);
            Check(Weights(saved, visible, 1) == std::vector<float>({7, 8, 10, 11, 5, 60}));
            Report("Block 12: layer 0 -> layer 1; revision: ", rev, " -> ", visible.StructureRevision);
            Report("Weight shapes: [", old->DenseIR.Tensors[0].Shape[0], ", ", old->DenseIR.Tensors[0].Shape[1],
                "] -> [", visible.DenseIR.Tensors[0].Shape[0], ", ", visible.DenseIR.Tensors[0].Shape[1], "] (layer 0)");
            Report("Weight shapes: [", old->DenseIR.Tensors[1].Shape[0], ", ", old->DenseIR.Tensors[1].Shape[1],
                "] -> [", visible.DenseIR.Tensors[1].Shape[0], ", ", visible.DenseIR.Tensors[1].Shape[1], "] (layer 1)");
            Report("Reference row evaluation: ", before, " -> ", after, " (expected 50 -> 23)");
            Report("APC address unchanged; updated weight 60 retained; pass: ", saved.LastPass,
                "; parameter epoch: ", saved.ParameterEpoch);
            Check(engine.Prepare({rev + 1, 6, 8, {{14, 0, 1}, {12, 0, 2}}}) == Status::Capacity);
            Mutate(engine, {{12, dense::INACTIVE_LAYER, 0}, {14, 0, 0}});
            Check(Weights(engine.Capture(), *engine.Model(), 1) == std::vector<float>({90, 7, 8, 120, 10, 11}));
            Mutate(engine, {{14, dense::INACTIVE_LAYER, 0}, {12, 0, 1}});
            Check(Weights(engine.Capture(), *engine.Model(), 0) == std::vector<float>({1, 2, 3, 4, 5, 60}));
            Report("Capacity rejection, deactivation/reactivation and weight preservation verified.");

            if (!engine.UseGPU())
            {
                const auto active = engine.Model();
                std::latch begun{1};
                std::latch finish{1};
                std::jthread worker([&] {
                    Check(engine.ExecuteCPU(active->StructureRevision, Access::Read, [&](const dense::DensePass& pass) {
                        begun.count_down();
                        finish.wait();
                        Check(pass.model.StructureRevision == active->StructureRevision);
                    }) == Submitted::Submitted);
                });
                begun.wait();
                const auto pass = engine.LastPass();
                const auto prepared = engine.Prepare({active->StructureRevision, pass + 3, pass + 5, {{12, 1, 1}}});
                if (prepared != Status::Prepared)
                {
                    finish.count_down();
                    Check(false);
                }
                auto blocked = Submitted::Stale;
                try
                {
                    Pass(engine);
                    Pass(engine);
                    Advance(engine);
                    blocked = engine.ExecuteCPU(engine.Model()->StructureRevision, Access::Write, {});
                }
                catch (...)
                {
                    finish.count_down();
                    throw;
                }
                finish.count_down();
                worker.join();
                Check(blocked == Submitted::Busy);
                Report("Concurrent CPU reader retained its revision; conflicting writer rejected.");
            }
            else Report("CPU concurrency scenario: not applicable to GPU execution.");
            image = engine.Finalize();
            Check(!engine.Model());
            Check(!engine.Cancel());
            Reject<std::logic_error>([&] { (void)engine.Capture(); });
            Report("Session finalized at revision ", image.StructureRevision, "; validating restoration.");
        }
        const auto inspect = [&] { return sn::ModelRuntime(fixture.Fabric.get()).InspectDenseModel(1); };
        Reject<std::runtime_error>(inspect);
        Reject([&] { dense::DenseMutationEngine missing_image(fixture.Fabric, 1, fixture.Config); });
        Check(!fixture.Fabric->FlushNumericalBacking());
        auto corrupt = image;
        ++corrupt.Regions.back().APC.Generation;
        Reject([&] { dense::DenseMutationEngine invalid(fixture.Fabric, 1, fixture.Config, &corrupt); });
        Reject<std::runtime_error>(inspect);
        auto different_layout = fixture.Config;
        different_layout.Blocks.back().Placements.front().Weight.front().Region = O;
        Reject([&] { dense::DenseMutationEngine invalid(fixture.Fabric, 1, different_layout, &image); });
        {
            dense::DenseMutationEngine reopened(fixture.Fabric, 1, fixture.Config, &image);
            Check(inspect().StructureRevision == image.StructureRevision);
            (void)reopened.Finalize();
        }
        Fixture fresh;
        dense::DenseMutationEngine restored(fresh.Fabric, 1, fresh.Config, &image);
        const auto roundtrip = restored.Finalize();
        Check(roundtrip.StructureRevision == image.StructureRevision && roundtrip.Layers == image.Layers &&
              roundtrip.LastPass == image.LastPass && roundtrip.ParameterEpoch == image.ParameterEpoch &&
              roundtrip.Regions.size() == image.Regions.size());
        for (size_t i = 0; i < image.Regions.size(); ++i) Check(roundtrip.Regions[i].Bytes == image.Regions[i].Bytes);
        Report("Invalid images rejected; restored ", roundtrip.Regions.size(), " numerical regions byte-for-byte.");
    }

    void RunLimits()
    {
        Fixture fixture;
        auto bad_catalog = fixture.Config;
        bad_catalog.Blocks.front().Placements.front().Initialized = false;
        Reject([&] { dense::DenseMutationEngine bad(fixture.Fabric, 1, bad_catalog); });
        bad_catalog = fixture.Config;
        auto& reserve_tile = bad_catalog.Blocks.back().Placements.front().Weight.front();
        reserve_tile.Offset = 1;
        Reject([&] { dense::DenseMutationEngine bad(fixture.Fabric, 1, bad_catalog); });
        auto limited = fixture.Config;
        limited.MaxModelBindings = 5;
        Reject([&] { dense::DenseMutationEngine bad(fixture.Fabric, 1, limited); });
        limited.MaxModelBindings = 6;
        limited.Blocks[3].Placements.front().Initialized = false;
        dense::DenseMutationEngine constrained(fixture.Fabric, 1, limited);
        const auto current = constrained.Model()->StructureRevision;
        // The candidate fits the descriptor budget, but needs more
        // row-expanded bindings than the total host budget allows.
        Check(constrained.Prepare({current, 3, 4, {{12, 0, 0}}}) == Status::Capacity);
        Check(constrained.Prepare({current, 3, 4, {{14, 0, 2}}}) == Status::Invalid);
        Check(constrained.Model()->StructureRevision == current);
        Report("Invalid tiles, uninitialized placements and binding limits rejected.");
        const auto before = constrained.Finalize();

        dense::DenseMutationEngine engine(fixture.Fabric, 1, fixture.Config);
        if (engine.UseGPU())
        {
            Mutate(engine, {{12, 0, 0}});
            Report("CPU writer exclusion scenario: not applicable to GPU execution.");
        }
        else
        {
            Check(engine.Prepare({current, 3, 4, {{12, 0, 0}}}) == Status::Prepared);
            Pass(engine);
            std::latch writing{1};
            std::latch finish{1};
            std::jthread writer([&]
            {
                Check(engine.ExecuteCPU(current, Access::Write, [&](const auto&)
                {
                    writing.count_down();
                    finish.wait();
                }) == Submitted::Submitted);
            });
            writing.wait();
            const auto blocked = engine.Advance();
            const auto unchanged = engine.Model()->StructureRevision;
            finish.count_down();
            writer.join();
            Check(blocked == Status::Busy && unchanged == current);
            Report("Publication blocked by active CPU writer; revision unchanged: ", unchanged);
            Advance(engine);
        }
        const auto after = engine.Finalize();
        Check(after.StructureRevision == current + 1 && after.Regions.size() == before.Regions.size());
        for (size_t i = 0; i < after.Regions.size(); ++i)
            Check(after.Regions[i].Bytes == before.Regions[i].Bytes);
        Report("Revision: ", current, " -> ", after.StructureRevision, "; all ", after.Regions.size(),
            " provisioned regions unchanged byte-for-byte.");
    }

    void RunSharedReservation()
    {
        auto fabric = std::make_shared<sn::APCFinilizer>();
        dense::DenseModelDynamics ir;
        ir.TopologyFingerPrint = std::string(64, 'c');
        ir.Tensors = {{"weight", dense::TensorRole::Parameter, F32, 0, {1, 1}, {{0, W, 0, 0, 1}}}};
        ir.Graph = dense::OperatorGraph{{{dense::OperatorKind::Linear, 0, 0}}, 1};
        std::array<gmi::BuildModelDescriptionIndivisually, 2> models{};
        for (uint32_t i = 0; i < models.size(); ++i)
        {
            auto& model = models[i];
            model.Instance = i + 1;
            model.Model = gmi::ModelRepresentation::DENSE_TENSOR_STATE;
            model.StructuralADaptationAllowed = true;
            model.Layers = {{0, 2, {{i}}}};
            model.Configuration = ir.Encode();
        }
        gmi::ModelIRBuildStorage storage;
        Check(storage.Build(models, 3));
        sn::CoreOfFabricCoordinator::FabricInitConf init{};
        init.ModelDescription = storage.View();
        Schema::FabricRegionConfig regions{};
        regions.ActiveRegionMask = sn::ADS::RegionBit(W);
        regions.BatchCapacity = 1;
        Check(fabric->InitializeFabric(3, sn::MINIMUM_APC_CELL_COUNT, regions, 1, init));

        std::array<dense::DenseBlock, 3> blocks;
        for (uint32_t slot = 0; slot < blocks.size(); ++slot)
        {
            Schema::RegionSchemaTable row{};
            Schema::MakeDisabledSchemaTable(row);
            row[static_cast<size_t>(W)] = Region(W, 1, slot < 2 ? slot + 1 : 0);
            sn::AdaptivePackedCellContainer apc;
            Check(fabric->CreateAPC(apc, row));
            const auto generation = apc.GetAPCCache()->CurrentGeneration_;
            auto weight = fabric->PinNumericRegion<float>(slot, W, 0, generation);
            Check(weight.RawSpan().has_value());
            (*weight.RawSpan())[0] = static_cast<float>(slot + 1);
            blocks[slot] = {slot + 1, {slot + 10}, {{slot, generation}},
                {{0, true, {1}, {{slot, W, 0, 0, 0, 1, 1, 1}}, {}}}};
        }

        dense::DenseMutationConfig first;
        first.Blocks = {blocks[0], blocks[2]};
        first.Layers = {{blocks[0].Id}};
        first.MaxDeviceSegments = 2;
        auto second = first;
        second.Blocks.front() = blocks[1];
        second.Layers.front() = {blocks[1].Id};

        dense::DenseMutationEngine first_engine(fabric, 1, std::move(first));
        Reject([&] { dense::DenseMutationEngine conflicting(fabric, 2, second); });
        Report("Conflicting APC reservation rejected for model 2.");
        sn::ModelRuntime runtime(fabric.get());
        Check(runtime.DenseStructureRevision(2) == models[1].StructureRevision);
        auto unclaimed = fabric->PinNumericRegion<float>(1, W, 0, blocks[1].APCs[0].Generation);
        Check(unclaimed.IsValid());
        unclaimed = {};

        auto independent = second;
        independent.Blocks.pop_back();
        {
            dense::DenseMutationEngine second_engine(fabric, 2, std::move(independent));
            fabric->ShutDownFabric();
            Check(fabric->IsFabricActive() && first_engine.Model() && second_engine.Model());
            Report("Independent models coexist; Fabric shutdown blocked by active leases.");
            (void)second_engine.Finalize();
        }
        Check(runtime.InspectDenseModel(1).StructureRevision == models[0].StructureRevision);
        (void)first_engine.Finalize();
        dense::DenseMutationEngine second_engine(fabric, 2, std::move(second));
        Check(second_engine.Model()->Assignments.front().front().Slot == 1);
        Report("Released reservation reused; model 2 APC slot: ", second_engine.Model()->Assignments.front().front().Slot);
    }

    void RunNumericalHandoff()
    {
        struct ScratchDirectory
        {
            std::filesystem::path Path = std::filesystem::temp_directory_path() /
                ("supernova-dense-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));

            ScratchDirectory() { Check(std::filesystem::create_directory(Path)); }
            ~ScratchDirectory()
            {
                std::error_code error;
                std::filesystem::remove_all(Path, error);
            }
        } scratch;
        Fixture fixture(scratch.Path / "numerical.bin");
        Check(fixture.Fabric->IsDiskPaged() && fixture.Fabric->FlushNumericalBacking());
        Report("Disk-backed numerical fixture initialized and flushed.");
        const auto inspect = [&] { return sn::ModelRuntime(fixture.Fabric.get()).DenseStructureRevision(1); };
        const auto installed = inspect();
        {
            dense::DenseMutationEngine engine(fixture.Fabric, 1, fixture.Config);
            Check(!fixture.Fabric->FlushNumericalBacking());
            Check(engine.Prepare({installed, 4, 5, {{12, 1, 1}}}) == Status::Prepared);
            Pass(engine, true);
            const auto image = engine.Finalize();
            Check(image.ParameterEpoch == 1 && image.StructureRevision == installed);
            Check(inspect() == installed && fixture.Fabric->FlushNumericalBacking());
            auto host = fixture.Fabric->PinNumericRegion<float>(2, W, 0,
                fixture.APCs[2].GetAPCCache()->CurrentGeneration_);
            Check(host.RawSpan() && (*host.RawSpan())[0] == 60);
            Report("Host value: ", (*host.RawSpan())[0], "; parameter epoch: ", image.ParameterEpoch,
                "; pending mutation not published.");
        }
        {
            dense::DenseMutationEngine engine(fixture.Fabric, 1, fixture.Config);
            if (engine.UseGPU())
                Pass(engine, true);
            else
            {
                Reject<std::runtime_error>([&]
                {
                    engine.ExecuteCPU(installed, Access::Write, [](const auto&)
                    {
                        throw std::runtime_error("Injected failed writer");
                    });
                });
                Reject<std::runtime_error>([&] { (void)engine.Finalize(); });
                Report("Injected CPU write failure rejected during finalization.");
            }
        }
        Reject<std::runtime_error>(inspect);
        Check(!fixture.Fabric->FlushNumericalBacking());
        fixture.Fabric->ShutDownFabric();
        Check(!fixture.Fabric->IsFabricActive());
        Report("Unsafe inspection/flush rejected after session loss; shutdown completed.");
    }

#if defined(SN_ACPP_ENABLED)
    // Exercise the existing generic scheduler as well as the Dense integration.
    int RunDeviceBanks()
    {
        using namespace sn::ComputerDetail;
        auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
        const auto gpu = std::ranges::find_if(devices,
            [](const auto& device) { return device.has(sycl::aspect::usm_device_allocations); });
        if (gpu == devices.end())
        {
            Report("No GPU with device USM allocation support found.");
            return 77;
        }

        auto runtime = std::make_shared<RuntimeAcpp>(*gpu);
        ResidentDeviceRegion<uint32_t> result(runtime);
        DevicePlanDoubleBuffer<uint32_t> plans(runtime);
        Check(result.Allocate(3) && plans.Allocate(1));
        using R = PlanUpdateResult;
        auto* const output = result.Data();
        const std::array first{11u};
        const std::array second{22u};
        const std::array third{33u};
        Check(plans.TryPublish(first) == R::ACCEPTED);
        Check(plans.ActiveView().Data == nullptr);
        auto first_read = plans.Submit(1, [=](uint64_t, DevicePlanView<uint32_t> plan)
        {
            output[0] = plan.Data[0];
        });
        Check(first_read.has_value());

        Check(plans.TryStage(second) == R::ACCEPTED);
        plans.CancelStage();
        Check(plans.TryActive(2) == R::INVALID && plans.Revision() == 1);
        Check(runtime->Wait(runtime->ControlQueue));
        Check(plans.TryStage(second) == R::ACCEPTED);
        Check(plans.TryActive(2, true) == R::ACCEPTED);
        auto second_view = plans.ActiveView();
        Check(second_view.Data && second_view.Revision == 2);
        auto second_read = runtime->ComputeQueue.single_task([=]
        {
            output[1] = second_view.Data[0];
        });
        plans.RecordUse(second_read);

        Check(plans.TryStage(third) == R::ACCEPTED);
        Check(plans.TryActive(3, true) == R::ACCEPTED);
        auto third_view = plans.ActiveView();
        Check(third_view.Data && third_view.Revision == 3);
        auto tail = runtime->ComputeQueue.single_task([=]
        {
            output[2] = third_view.Data[0];
        });
        plans.RecordUse(tail);
        std::array<uint32_t, 3> actual{};
        auto download = result.Download(actual, 0, {&tail, 1});
        if (!download || !result.Wait())
        {
            if (!runtime->Drain()) std::terminate();
            Check(false);
        }
        Check(actual == std::array{11u, 22u, 33u});
        Report("Descriptor values: ", actual[0], ", ", actual[1], ", ", actual[2], " (expected 11, 22, 33)");
        return 0;
    }
#endif


    int RunAll(int argc, char** argv)
    {
        using Clock = std::chrono::steady_clock;
        std::cout << "\n========== SuperNova DenseMutation tests ==========" << std::endl;
#if defined(SN_ACPP_ENABLED)
        std::cout << "Build: AdaptiveCpp enabled (backend selected per session)" << std::endl;
#else
        std::cout << "Build: CPU-only (AdaptiveCpp disabled)" << std::endl;
#endif
        if (argc == 2 && std::string_view(argv[1]) == "--gpu-banks")
        {
            std::cout << "[ RUN  ] RunDeviceBanks - GPU descriptor banks" << std::endl;
#if defined(SN_ACPP_ENABLED)
            try
            {
                const int result = RunDeviceBanks();
                std::cout << (result == 0 ? "[ PASS ]" : result == 77 ? "[ SKIP ]" : "[ FAIL ]")
                    << " RunDeviceBanks (exit " << result << ")" << std::endl;
                return result;
            }
            catch (const std::exception& error)
            {
                std::cout << "[ FAIL ] RunDeviceBanks: " << error.what() << std::endl;
                return 1;
            }
#else
            std::cout << "[ SKIP ] RunDeviceBanks - AdaptiveCpp is not enabled (exit 77)" << std::endl;
            return 77;
#endif
        }

        struct TestCase
        {
            const char* Name;
            const char* Description;
            void (*Work)();
        };
        const std::array tests{
            TestCase{"Run", "Mutation lifecycle and checkpoint restoration", Run},
            TestCase{"RunBias", "Bias growth and 64-bit revisions", RunBias},
            TestCase{"RunLimits", "Capacity, writer exclusion and no-copy publication", RunLimits},
            TestCase{"RunNumericalHandoff", "Disk-backed numerical state and failure handling", RunNumericalHandoff},
            TestCase{"RunSharedReservation", "Shared Fabric and exclusive APC reservations", RunSharedReservation}
        };
        const auto suite_start = Clock::now();
        size_t passed = 0;
        for (size_t i = 0; i < tests.size(); ++i)
        {
            const auto& test = tests[i];
            std::cout << "\n[ RUN  ] " << i + 1 << '/' << tests.size() << ' '
                << test.Name << " - " << test.Description << std::endl;
            const auto start = Clock::now();
            try
            {
                test.Work();
                ++passed;
                const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                std::cout << "[ PASS ] " << test.Name << " (" << elapsed << " ms)" << std::endl;
            }
            catch (const std::exception& error)
            {
                // Preserve the original fail-fast behavior.
                std::cout << "[ FAIL ] " << test.Name << ": " << error.what() << std::endl;
                std::cout << "Summary: " << passed << " passed, 1 failed, "
                    << tests.size() - i - 1 << " not run." << std::endl;
                return 1;
            }
        }
        const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - suite_start).count();
        std::cout << "\n========== DenseMutation summary ==========" << std::endl;
        std::cout << "Tests: " << passed << '/' << tests.size() << " passed, 0 failed" << std::endl;
        std::cout << "Elapsed: " << elapsed << " ms" << std::endl;
        std::cout << "Dedicated GPU descriptor-bank test: not requested (--gpu-banks)" << std::endl;
        std::cout << "DENSE MUTATION OVERALL: PASS" << std::endl;
        return 0;
    }

}
