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

package dql

import (
	"context"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/util/metric"
)

func pageShard(ids []int64, scores []float32, topK int64) *schemapb.SearchResultData {
	return &schemapb.SearchResultData{
		NumQueries: 1,
		TopK:       topK,
		Ids:        makeTestIntIDs(ids),
		Scores:     scores,
		Topks:      []int64{int64(len(ids))},
	}
}

func TestReduceSearchPaginationDedupAcrossShards(t *testing.T) {
	const total = 30
	allIDs := make([]int64, total)
	allScores := make([]float32, total)
	for i := range allIDs {
		allIDs[i] = int64(i + 1)
		allScores[i] = float32(total - i)
	}
	expected := make([]int64, total)
	copy(expected, allIDs)

	// Each shard owns an interleaved slice, and the first two rows are repeated
	// on a sibling shard. A paged merge must not emit a repeated PK and must not
	// lose a later row because a duplicate consumed one page slot.
	shards := func(topK int64) []*schemapb.SearchResultData {
		return []*schemapb.SearchResultData{
			pageShard([]int64{1, 4, 7, 10, 13, 16, 19, 22, 25, 28}, []float32{30, 27, 24, 21, 18, 15, 12, 9, 6, 3}, topK),
			pageShard([]int64{2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 1, 4}, []float32{29, 26, 23, 20, 17, 14, 11, 8, 5, 2, 30, 27}, topK),
			pageShard([]int64{3, 6, 9, 12, 15, 18, 21, 24, 27, 30}, []float32{28, 25, 22, 19, 16, 13, 10, 7, 4, 1}, topK),
		}
	}

	const pageSize = 5
	seen := make(map[int64]struct{}, total)
	var pages []int64
	for offset := int64(0); offset < total; offset += pageSize {
		topK := offset + pageSize
		result, err := reduceSearchResultDataNoGroupBy(
			context.Background(), shards(topK), 1, topK,
			metric.IP, schemapb.DataType_Int64, offset, false,
		)
		require.NoError(t, err)
		require.Len(t, result.Results.Topks, 1)
		require.LessOrEqual(t, result.Results.Topks[0], pageSize)

		ids := result.Results.GetIds().GetIntId().GetData()
		for _, id := range ids {
			_, duplicate := seen[id]
			require.False(t, duplicate, "page at offset %d repeated PK %d", offset, id)
			seen[id] = struct{}{}
			pages = append(pages, id)
		}
	}
	require.ElementsMatch(t, expected, pages)
	require.Len(t, pages, total)
}

func BenchmarkReduceSearchNoGroupBy100Shards(b *testing.B) {
	const (
		shards   = 100
		perShard = 100
	)
	results := make([]*schemapb.SearchResultData, shards)
	for shard := 0; shard < shards; shard++ {
		ids := make([]int64, perShard)
		scores := make([]float32, perShard)
		for i := 0; i < perShard; i++ {
			ids[i] = int64(shard*perShard + i + 1)
			scores[i] = float32(perShard - i)
		}
		results[shard] = pageShard(ids, scores, perShard)
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, err := reduceSearchResultDataNoGroupBy(
			context.Background(), results, 1, perShard,
			metric.IP, schemapb.DataType_Int64, 0, false,
		)
		if err != nil {
			b.Fatal(err)
		}
	}
}
