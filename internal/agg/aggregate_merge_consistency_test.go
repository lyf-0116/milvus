// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package agg

import (
	"fmt"
	"math/rand/v2"
	"sort"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

func int64Column(data []int64) *schemapb.FieldData {
	return genEmptyLongFieldData(schemapb.DataType_Int64, data)
}

func stringColumn(data []string) *schemapb.FieldData {
	return &schemapb.FieldData{
		Type: schemapb.DataType_VarChar,
		Field: &schemapb.FieldData_Scalars{Scalars: &schemapb.ScalarField{
			Data: &schemapb.ScalarField_StringData{StringData: &schemapb.StringArray{Data: data}},
		}},
	}
}

func TestGlobalAggregateMergeMatchesFullInput500Rounds(t *testing.T) {
	aggregates := []*planpb.Aggregate{
		{Op: planpb.AggregateOp_sum, FieldId: 2},
		{Op: planpb.AggregateOp_count, FieldId: 2},
		{Op: planpb.AggregateOp_min, FieldId: 2},
		{Op: planpb.AggregateOp_max, FieldId: 2},
	}
	reducer := NewGroupAggReducer(nil, aggregates, -1, makeTestSchema())

	for round := 0; round < 500; round++ {
		rows := 1 + rand.IntN(400)
		values := make([]int64, rows)
		var fullSum, fullMin, fullMax int64
		fullMin = int64(1<<62 - 1)
		fullMax = -fullMin
		for i := range values {
			values[i] = int64(rand.IntN(2001) - 1000)
			fullSum += values[i]
			fullMin = min(fullMin, values[i])
			fullMax = max(fullMax, values[i])
		}

		shardCount := 1 + rand.IntN(min(100, rows))
		partials := make([]*PartialAggregationResult, 0, shardCount)
		for shard := 0; shard < shardCount; shard++ {
			start := shard * rows / shardCount
			end := (shard + 1) * rows / shardCount
			shardValues := values[start:end]
			shardSum, shardMin, shardMax := int64(0), int64(0), int64(0)
			for i, value := range shardValues {
				shardSum += value
				if i == 0 {
					shardMin, shardMax = value, value
				} else {
					shardMin = min(shardMin, value)
					shardMax = max(shardMax, value)
				}
			}
			partial, err := reducer.DecodePartial([]*schemapb.FieldData{
				int64Column([]int64{shardSum}),
				int64Column([]int64{int64(len(shardValues))}),
				int64Column([]int64{shardMin}),
				int64Column([]int64{shardMax}),
			}, int64(len(shardValues)))
			require.NoError(t, err)
			partials = append(partials, partial)
		}

		merged, err := reducer.Merge(t.Context(), partials)
		require.NoError(t, err)
		final, err := reducer.Finalize(merged)
		require.NoError(t, err)
		require.Equal(t, []int64{fullSum, int64(rows), fullMin, fullMax},
			[]int64{
				final.GetFieldDatas()[0].GetScalars().GetLongData().GetData()[0],
				final.GetFieldDatas()[1].GetScalars().GetLongData().GetData()[0],
				final.GetFieldDatas()[2].GetScalars().GetLongData().GetData()[0],
				final.GetFieldDatas()[3].GetScalars().GetLongData().GetData()[0],
			}, "round %d", round)
	}
}

func TestGroupedAggregateMergeMatchesFullInput500Rounds(t *testing.T) {
	aggregates := []*planpb.Aggregate{
		{Op: planpb.AggregateOp_sum, FieldId: 2},
		{Op: planpb.AggregateOp_count, FieldId: 2},
	}
	reducer := NewGroupAggReducer([]int64{1}, aggregates, -1, makeTestSchema())

	for round := 0; round < 500; round++ {
		rows := 1 + rand.IntN(400)
		type state struct{ sum, count int64 }
		full := map[string]state{}
		rowKeys := make([]string, rows)
		rowValues := make([]int64, rows)
		for i := 0; i < rows; i++ {
			key := fmt.Sprintf("g%d", rand.IntN(17))
			value := int64(rand.IntN(2001) - 1000)
			rowKeys[i], rowValues[i] = key, value
			current := full[key]
			current.sum += value
			current.count++
			full[key] = current
		}

		shardCount := 1 + rand.IntN(min(80, rows))
		partials := make([]*PartialAggregationResult, 0, shardCount)
		for shard := 0; shard < shardCount; shard++ {
			shardState := map[string]state{}
			start := shard * rows / shardCount
			end := (shard + 1) * rows / shardCount
			for i := start; i < end; i++ {
				key, value := rowKeys[i], rowValues[i]
				current := shardState[key]
				current.sum += value
				current.count++
				shardState[key] = current
			}
			keys := make([]string, 0, len(shardState))
			for key := range shardState {
				keys = append(keys, key)
			}
			sort.Strings(keys)
			sums := make([]int64, len(keys))
			counts := make([]int64, len(keys))
			for i, key := range keys {
				sums[i], counts[i] = shardState[key].sum, shardState[key].count
			}
			partial, err := reducer.DecodePartial([]*schemapb.FieldData{
				stringColumn(keys), int64Column(sums), int64Column(counts),
			}, int64(len(keys)))
			require.NoError(t, err)
			partials = append(partials, partial)
		}

		merged, err := reducer.Merge(t.Context(), partials)
		require.NoError(t, err)
		final, err := reducer.Finalize(merged)
		require.NoError(t, err)
		keys := final.GetFieldDatas()[0].GetScalars().GetStringData().GetData()
		sums := final.GetFieldDatas()[1].GetScalars().GetLongData().GetData()
		counts := final.GetFieldDatas()[2].GetScalars().GetLongData().GetData()
		require.Len(t, keys, len(sums))
		require.Len(t, keys, len(counts))
		got := make(map[string]state, len(keys))
		for i, key := range keys {
			got[key] = state{sum: sums[i], count: counts[i]}
		}
		require.Equal(t, full, got, "round %d", round)
	}
}
