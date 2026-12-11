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

package queryclient

import (
	"context"
	"testing"
	"time"

	"github.com/cockroachdb/errors"
	"github.com/stretchr/testify/require"
)

func TestRunShardFanoutReturnsOnFirstFailure(t *testing.T) {
	firstErr := errors.New("shard failed")
	started := make(chan struct{})
	release := make(chan struct{})

	begin := time.Now()
	_, err := runShardFanout(context.Background(), 2, func(ctx context.Context, index int) (ShardPlan, error) {
		if index == 0 {
			close(started)
			return ShardPlan{}, firstErr
		}
		<-started
		defer close(release)
		select {
		case <-ctx.Done():
			return ShardPlan{}, ctx.Err()
		case <-time.After(10 * time.Second):
			return ShardPlan{}, nil
		}
	})
	require.ErrorIs(t, err, firstErr)
	require.Less(t, time.Since(begin), time.Second, "a failed shard must not wait for its siblings")
	select {
	case <-release:
	case <-time.After(time.Second):
		t.Fatal("sibling was not canceled")
	}
}

func TestRunShardFanoutReturnsCallerCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	block := make(chan struct{})
	defer close(block)
	_, err := runShardFanout(ctx, 2, func(context.Context, int) (ShardPlan, error) {
		<-block
		return ShardPlan{}, nil
	})
	require.ErrorIs(t, err, context.Canceled)
}

func TestRunShardFanoutDeadlineDoesNotWaitForUnresponsiveShard(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	block := make(chan struct{})
	defer close(block)

	begin := time.Now()
	_, err := runShardFanout(ctx, 2, func(context.Context, int) (ShardPlan, error) {
		// Deliberately ignore cancellation, like a stuck transport.
		<-block
		return ShardPlan{}, nil
	})
	require.ErrorIs(t, err, context.DeadlineExceeded)
	require.Less(t, time.Since(begin), time.Second)
}
