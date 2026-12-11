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
	"container/heap"
	"math"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// searchHitIdentity identifies one logical hit across shard results. Element
// indices are part of the identity: the same document can contribute more than
// one element-level hit.
type searchHitIdentity struct {
	pk      any
	element int32
	hasElem bool
}

func searchHitKeyAt(data *schemapb.SearchResultData, row int64) searchHitIdentity {
	key := searchHitIdentity{pk: typeutil.GetPK(data.GetIds(), row)}
	if elems := data.GetElementIndices().GetData(); row >= 0 && row < int64(len(elems)) {
		key.element = elems[row]
		key.hasElem = true
	}
	return key
}

type searchMergeItem struct {
	shard int
	row   int64
	score float32
}

// searchMergeHeap merges already-sorted shard result lists for one query
// vector. The old reducer scanned every shard for every emitted row, which is
// O(hits*shards); the heap keeps the same ordering in O(hits*log(shards)).
type searchMergeHeap struct {
	data    []*schemapb.SearchResultData
	offsets [][]int64
	qi      int64
	cursors []int64
	items   []searchMergeItem
}

func newSearchMergeHeap(data []*schemapb.SearchResultData, offsets [][]int64, qi int64) *searchMergeHeap {
	merge := &searchMergeHeap{
		data:    data,
		offsets: offsets,
		qi:      qi,
		cursors: make([]int64, len(data)),
		items:   make([]searchMergeItem, 0, len(data)),
	}
	for shard := range data {
		merge.pushHead(shard)
	}
	heap.Init(merge)
	return merge
}

func (h *searchMergeHeap) Len() int { return len(h.items) }

func (h *searchMergeHeap) Less(i, j int) bool {
	return h.better(h.items[i], h.items[j])
}

func (h *searchMergeHeap) Swap(i, j int) {
	h.items[i], h.items[j] = h.items[j], h.items[i]
}

func (h *searchMergeHeap) Push(value any) {
	h.items = append(h.items, value.(searchMergeItem))
}

func (h *searchMergeHeap) Pop() any {
	last := len(h.items) - 1
	value := h.items[last]
	h.items[last] = searchMergeItem{}
	h.items = h.items[:last]
	return value
}

func (h *searchMergeHeap) better(a, b searchMergeItem) bool {
	aNaN, bNaN := math.IsNaN(float64(a.score)), math.IsNaN(float64(b.score))
	if aNaN != bNaN {
		return bNaN
	}
	if !aNaN {
		if a.score > b.score {
			return true
		}
		if a.score < b.score {
			return false
		}
	}
	dataA, dataB := h.data[a.shard], h.data[b.shard]
	if typeutil.CompareSearchResultTieKey(dataA, a.row, dataB, b.row) {
		return true
	}
	if typeutil.CompareSearchResultTieKey(dataB, b.row, dataA, a.row) {
		return false
	}
	// Equal score, PK and element: keep the order stable so a duplicate can be
	// removed deterministically instead of depending on heap internals.
	if a.shard != b.shard {
		return a.shard < b.shard
	}
	return a.row < b.row
}

func (h *searchMergeHeap) pushHead(shard int) {
	if shard < 0 || shard >= len(h.data) {
		return
	}
	cursor := h.cursors[shard]
	if cursor >= h.data[shard].GetTopks()[h.qi] {
		return
	}
	row := h.offsets[shard][h.qi] + cursor
	heap.Push(h, searchMergeItem{
		shard: shard,
		row:   row,
		score: h.data[shard].GetScores()[row],
	})
}

// Next returns the best not-yet-returned hit. It advances the source shard and
// immediately makes its next hit available.
func (h *searchMergeHeap) Next() (int, int64, bool) {
	if len(h.items) == 0 {
		return -1, -1, false
	}
	item := heap.Pop(h).(searchMergeItem)
	h.cursors[item.shard]++
	h.pushHead(item.shard)
	return item.shard, item.row, true
}
